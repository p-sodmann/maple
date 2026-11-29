//! macOS backend: ImageCaptureCore.
//!
//! **Every Objective-C call happens on the main dispatch queue**, and every
//! Objective-C object lives in a main-thread `thread_local` ([`Main`]). The
//! framework delivers its delegate messages on the main thread anyway, and
//! the app's main thread is already running the run loop that drains that
//! queue (winit's `NSApplication`), so nothing extra has to be pumped.
//! Worker threads never hold an object: they post a closure with
//! [`on_main`] and wait on [`Shared`] — plain Rust data behind a condvar —
//! or on a channel. That is what makes [`Session`] `Send + Sync` without a
//! single `unsafe impl Send`.
//!
//! The one rule that follows: **never block the main thread on any of
//! this.** A wait from the UI thread would wait for work queued behind
//! itself. The public API says "call from a worker" for that reason.
//!
//! Main-thread borrows of [`Main`] are kept short and never span a call into
//! the framework, because the framework may call a delegate method back
//! synchronously and the delegate borrows [`Main`] too.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::{mpsc, Condvar, Mutex, MutexGuard, Once, OnceLock};
use std::time::{Duration, Instant, UNIX_EPOCH};

use block2::RcBlock;
use dispatch2::DispatchQueue;
use objc2::rc::Retained;
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2::{define_class, msg_send, sel, AnyThread, ClassType, Message};
use objc2_core_graphics::CGImage;
use objc2_foundation::{NSArray, NSData, NSDictionary, NSError, NSObject};
use objc2_image_capture_core::{
    ICAuthorizationStatus, ICAuthorizationStatusAuthorized, ICCameraDevice,
    ICCameraDeviceDelegate, ICCameraFile, ICCameraItem, ICDevice, ICDeviceBrowser,
    ICDeviceBrowserDelegate, ICDeviceDelegate, ICDeviceLocationTypeMask, ICDeviceTypeMask,
    ICMediaPresentation,
};

use crate::{sanitise_id, DeviceInfo, OpenStatus, RemoteFile};

/// Largest single read asked of a device. A ProRAW DNG is ~75 MB; reading it
/// in one request would hold the whole thing twice (NSData + Vec) and give a
/// stalled cable nothing to time out on until the end.
const READ_CHUNK: u64 = 8 << 20;

/// How often a phone that refused the session for being locked is asked
/// again. Each ask is what makes an unlocked phone show its Trust prompt.
const LOCKED_RETRY_EVERY: Duration = Duration::from_secs(3);

/// How long a fully catalogued device must stay quiet before its catalog is
/// taken as complete without the completion message.
const CATALOG_QUIET: Duration = Duration::from_secs(3);

// ── State visible to every thread ─────────────────────────────────────

/// One attached device's session, as every thread sees it.
///
/// **Per device, not per [`Session`].** The framework session is opened
/// once and kept for as long as the device is attached; every scan shares
/// it. Opening and closing it per scan raced: the old scan's close landed
/// after the next scan's open had begun, and took the new session's state
/// and file list down with it — a scan stuck on "Scanning…" forever, or
/// reading nothing.
#[derive(Default)]
struct DevState {
    /// An open has been asked for and not yet answered or closed.
    requested: bool,
    /// `None` until the device answers the open request.
    opened: Option<Result<(), String>>,
    catalog_ready: bool,
    /// A locked iPhone, or one not yet told to trust this computer.
    restricted: bool,
    removed: bool,
    percent: Option<u32>,
    /// The open was refused because the phone was locked; ask again once
    /// it is not.
    refused_while_locked: bool,
    /// Last time the catalog visibly moved: items added, or the restriction
    /// lifting (which is when an iPhone starts listing). The fallback for a
    /// completion message that does not come a second time.
    last_activity: Option<Instant>,
}

#[derive(Default)]
struct State {
    generation: u64,
    devices: Vec<DeviceInfo>,
    /// Keyed by device id, one per attached device.
    sessions: HashMap<String, DevState>,
    /// Issues each [`Session`] its own file-list slot in [`Main::files`].
    next_token: u64,
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

fn shared() -> &'static Shared {
    static SHARED: OnceLock<Shared> = OnceLock::new();
    SHARED.get_or_init(|| Shared { state: Mutex::new(State::default()), changed: Condvar::new() })
}

fn lock() -> MutexGuard<'static, State> {
    // A panic while holding this lock leaves plain data behind, never a
    // broken invariant worth refusing to read.
    shared().state.lock().unwrap_or_else(|e| e.into_inner())
}

fn update(f: impl FnOnce(&mut State)) {
    f(&mut lock());
    shared().changed.notify_all();
}

fn update_session(id: &str, f: impl FnOnce(&mut DevState)) {
    update(|s| {
        if let Some(d) = s.sessions.get_mut(id) {
            f(d);
        }
    });
}

// ── State that only the main thread touches ───────────────────────────

#[derive(Default)]
struct Main {
    browser: Option<Retained<ICDeviceBrowser>>,
    /// The browser and each device hold their delegate weakly; this is the
    /// strong reference.
    delegate: Option<Retained<Delegate>>,
    cameras: HashMap<String, Retained<ICCameraDevice>>,
    /// Keyed by [`Session`] token, index-aligned with the `RemoteFile`s that
    /// session handed out. Per session rather than per device, so a copy
    /// still running against an older scan's indices cannot read the wrong
    /// file after a newer scan re-listed the phone.
    files: HashMap<u64, Vec<Retained<ICCameraFile>>>,
}

thread_local! {
    static MAIN: RefCell<Main> = RefCell::new(Main::default());
}

/// A short borrow of [`Main`]. Never call into the framework inside it.
fn with_main<R>(f: impl FnOnce(&mut Main) -> R) -> R {
    MAIN.with(|m| f(&mut m.borrow_mut()))
}

fn on_main(f: impl FnOnce() + Send + 'static) {
    DispatchQueue::main().exec_async(f);
}

fn device_id(device: &ICDevice) -> String {
    let raw = unsafe { device.persistentIDString().or_else(|| device.UUIDString()) };
    sanitise_id(&raw.map(|s| s.to_string()).unwrap_or_default())
}

// ── The delegate ──────────────────────────────────────────────────────

define_class!(
    // SAFETY: NSObject has no subclassing requirements and `Delegate`
    // does not implement `Drop`.
    #[unsafe(super(NSObject))]
    struct Delegate;

    unsafe impl NSObjectProtocol for Delegate {}

    unsafe impl ICDeviceBrowserDelegate for Delegate {
        #[unsafe(method(deviceBrowser:didAddDevice:moreComing:))]
        fn did_add_device(&self, _browser: &ICDeviceBrowser, device: &ICDevice, _more: bool) {
            device_added(device);
        }

        #[unsafe(method(deviceBrowser:didRemoveDevice:moreGoing:))]
        fn did_remove_device(&self, _browser: &ICDeviceBrowser, device: &ICDevice, _more: bool) {
            device_removed(device);
        }
    }

    unsafe impl ICDeviceDelegate for Delegate {
        #[unsafe(method(device:didCloseSessionWithError:))]
        fn did_close_session(&self, device: &ICDevice, error: Option<&NSError>) {
            let id = device_id(device);
            tracing::debug!("session closed by the device: {:?}", error.map(|e| e.localizedDescription().to_string()));
            update_session(&id, |d| {
                d.requested = false;
                d.opened = None;
                d.catalog_ready = false;
            });
        }

        #[unsafe(method(didRemoveDevice:))]
        fn did_remove(&self, device: &ICDevice) {
            device_removed(device);
        }

        #[unsafe(method(device:didOpenSessionWithError:))]
        fn did_open_session(&self, device: &ICDevice, error: Option<&NSError>) {
            let id = device_id(device);
            let result = match error {
                Some(e) => Err(e.localizedDescription().to_string()),
                None => Ok(()),
            };
            let restricted = with_main(|m| m.cameras.get(&id).cloned())
                .is_some_and(|c| unsafe { c.isAccessRestrictedAppleDevice() });
            if let Some(camera) = with_main(|m| m.cameras.get(&id).cloned()) {
                prefer_originals(&camera);
            }
            update_session(&id, |d| {
                d.restricted = restricted;
                match result {
                    // A locked iPhone refuses the open ("Please unlock").
                    // That is a wait, not a failure: leave it unopened and
                    // `wait_for_catalog` asks again once it is unlocked.
                    Err(e) if restricted => {
                        tracing::debug!("open refused while locked: {e}");
                        d.refused_while_locked = true;
                    }
                    other => {
                        tracing::debug!("session opened: {other:?}, restricted={restricted}");
                        d.opened = Some(other);
                    }
                }
            });
        }
    }

    unsafe impl ICCameraDeviceDelegate for Delegate {
        #[unsafe(method(cameraDevice:didAddItems:))]
        fn did_add_items(&self, camera: &ICCameraDevice, items: &NSArray<ICCameraItem>) {
            tracing::trace!("device added {} items", items.count());
            update_session(&device_id(camera), |d| d.last_activity = Some(Instant::now()));
        }

        #[unsafe(method(cameraDevice:didRemoveItems:))]
        fn did_remove_items(&self, _camera: &ICCameraDevice, _items: &NSArray<ICCameraItem>) {}

        #[unsafe(method(cameraDevice:didReceiveThumbnail:forItem:error:))]
        fn did_receive_thumbnail(
            &self,
            _camera: &ICCameraDevice,
            _thumbnail: Option<&CGImage>,
            _item: &ICCameraItem,
            _error: Option<&NSError>,
        ) {
        }

        #[unsafe(method(cameraDevice:didReceiveMetadata:forItem:error:))]
        fn did_receive_metadata(
            &self,
            _camera: &ICCameraDevice,
            _metadata: Option<&NSDictionary>,
            _item: &ICCameraItem,
            _error: Option<&NSError>,
        ) {
        }

        #[unsafe(method(cameraDevice:didRenameItems:))]
        fn did_rename_items(&self, _camera: &ICCameraDevice, _items: &NSArray<ICCameraItem>) {}

        #[unsafe(method(cameraDeviceDidChangeCapability:))]
        fn did_change_capability(&self, _camera: &ICCameraDevice) {}

        #[unsafe(method(cameraDevice:didReceivePTPEvent:))]
        fn did_receive_ptp_event(&self, _camera: &ICCameraDevice, _event: &NSData) {}

        #[unsafe(method(deviceDidBecomeReadyWithCompleteContentCatalog:))]
        fn did_complete_catalog(&self, camera: &ICCameraDevice) {
            let (restricted, n) = unsafe {
                (camera.isAccessRestrictedAppleDevice(), camera.mediaFiles().map_or(0, |f| f.count()))
            };
            tracing::debug!("catalog complete: {n} media items, restricted={restricted}");
            // A locked phone completes an *empty* catalog. That is not the
            // answer; the real one comes once it is unlocked.
            if !restricted {
                update_session(&device_id(camera), |d| d.catalog_ready = true);
            }
        }

        #[unsafe(method(cameraDeviceDidRemoveAccessRestriction:))]
        fn did_remove_restriction(&self, device: &ICDevice) {
            tracing::debug!("access restriction removed");
            update_session(&device_id(device), |d| {
                d.restricted = false;
                d.last_activity = Some(Instant::now());
            });
        }

        #[unsafe(method(cameraDeviceDidEnableAccessRestriction:))]
        fn did_enable_restriction(&self, device: &ICDevice) {
            tracing::debug!("access restriction enabled");
            update_session(&device_id(device), |d| d.restricted = true);
        }
    }
);

impl Delegate {
    fn new() -> Retained<Self> {
        let this = Self::alloc().set_ivars(());
        unsafe { msg_send![super(this), init] }
    }
}

fn device_added(device: &ICDevice) {
    if !device.isKindOfClass(ICCameraDevice::class()) {
        return;
    }
    // SAFETY: just checked the class.
    let camera: Retained<ICCameraDevice> = unsafe { Retained::cast_unchecked(device.retain()) };
    let id = device_id(device);
    let name = unsafe { device.name() }
        .map(|n| n.to_string())
        .filter(|n| !n.trim().is_empty())
        .unwrap_or_else(|| "Camera".to_owned());
    tracing::info!("device attached: {name} ({id})");
    with_main(|m| m.cameras.insert(id.clone(), camera));
    update(|s| {
        // A fresh attach is a fresh device as far as sessions go.
        s.sessions.insert(id.clone(), DevState::default());
        s.devices.retain(|d| d.id != id);
        s.devices.push(DeviceInfo { id, name });
        s.generation += 1;
    });
}

fn device_removed(device: &ICDevice) {
    let id = device_id(device);
    let known = with_main(|m| m.cameras.remove(&id).is_some());
    if known {
        tracing::info!("device detached: {id}");
    }
    update(|s| {
        let before = s.devices.len();
        s.devices.retain(|d| d.id != id);
        if s.devices.len() != before {
            s.generation += 1;
        }
        if let Some(d) = s.sessions.get_mut(&id) {
            d.removed = true;
        }
    });
}

/// Ask for the files the phone actually holds rather than JPEGs transcoded
/// from them — the framework's default for an iPhone. The original is what
/// the content hash should name: it is the same bytes another machine, or a
/// later import of the same phone, will see.
fn prefer_originals(camera: &ICCameraDevice) {
    unsafe { camera.setMediaPresentation(ICMediaPresentation::OriginalAssets) };
}

// ── Public surface ────────────────────────────────────────────────────

pub fn start_watching() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        on_main(|| {
            let delegate = Delegate::new();
            let browser = unsafe { ICDeviceBrowser::new() };
            unsafe {
                browser.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
                browser.setBrowsedDeviceTypeMask(ICDeviceTypeMask(
                    ICDeviceTypeMask::Camera.0 | ICDeviceLocationTypeMask::Local.0,
                ));
            }
            with_main(|m| {
                m.browser = Some(browser.clone());
                m.delegate = Some(delegate);
            });
            unsafe { browser.start() };
            tracing::debug!("ImageCaptureCore device browser started");
        });
    });
}

pub fn devices() -> Vec<DeviceInfo> {
    lock().devices.clone()
}

pub fn generation() -> u64 {
    lock().generation
}

pub struct Session {
    device: DeviceInfo,
    files: Vec<RemoteFile>,
    token: u64,
}

impl Session {
    pub fn open(
        id: &str,
        timeout: Duration,
        on_status: &mut dyn FnMut(OpenStatus),
        cancelled: &dyn Fn() -> bool,
    ) -> anyhow::Result<Self> {
        let device = devices()
            .into_iter()
            .find(|d| d.id == id)
            .ok_or_else(|| anyhow::anyhow!("that device is no longer attached"))?;
        // Ask for the device session unless it is already open, already
        // being opened, or a previous attempt failed (then ask again).
        let (ask, token) = {
            let mut s = lock();
            s.next_token += 1;
            let token = s.next_token;
            let d = s.sessions.entry(id.to_owned()).or_default();
            if matches!(d.opened, Some(Err(_))) {
                d.opened = None;
                d.requested = false;
            }
            let ask = !d.requested && d.opened.is_none();
            if ask {
                d.requested = true;
                d.last_activity = Some(Instant::now());
            }
            (ask, token)
        };
        shared().changed.notify_all();
        if ask {
            on_status(OpenStatus::Authorizing);
            request_open(id.to_owned());
        } else {
            tracing::debug!("{}: reusing the open device session", device.name);
        }

        wait_for_catalog(&device, timeout, on_status, cancelled)?;
        let files = list_files(id, token, timeout)?;
        tracing::info!("{}: {} files in catalog", device.name, files.len());
        Ok(Self { device, files, token })
    }

    pub fn device(&self) -> &DeviceInfo {
        &self.device
    }

    pub fn files(&self) -> &[RemoteFile] {
        &self.files
    }

    pub fn read(&self, index: usize, timeout: Duration) -> anyhow::Result<Vec<u8>> {
        let file = self
            .files
            .get(index)
            .ok_or_else(|| anyhow::anyhow!("no file {index} on {}", self.device.name))?;
        let mut out = Vec::with_capacity(file.size as usize);
        while (out.len() as u64) < file.size {
            let offset = out.len() as u64;
            let len = READ_CHUNK.min(file.size - offset);
            let chunk = read_chunk(self.token, index, offset, len, timeout).map_err(|e| {
                anyhow::anyhow!("reading {} from {}: {e}", file.rel_path, self.device.name)
            })?;
            if chunk.is_empty() {
                anyhow::bail!(
                    "{} ended early reading {} ({} of {} bytes)",
                    self.device.name,
                    file.rel_path,
                    offset,
                    file.size
                );
            }
            out.extend_from_slice(&chunk);
        }
        Ok(out)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // Only this snapshot's file list goes. The device session stays
        // open for the next scan; it ends when the device is detached.
        let token = self.token;
        on_main(move || {
            with_main(|m| m.files.remove(&token));
        });
    }
}

/// Authorise, then open. Runs on the main queue; the outcome lands in
/// [`Shared`] through the delegate.
fn request_open(id: String) {
    on_main(move || {
        let Some(browser) = with_main(|m| m.browser.clone()) else {
            update_session(&id, |d| d.opened = Some(Err("device browser not running".into())));
            return;
        };
        // The authorisation API is in the headers on every platform but
        // only *implemented* on some: on macOS the selector does not exist,
        // and sending it aborts the process. Where it is absent there is
        // nothing to ask, so open straight away.
        if !browser.respondsToSelector(sel!(requestContentsAuthorizationWithCompletion:)) {
            open_session(&id);
            return;
        }
        let id_for_block = id.clone();
        let block = RcBlock::new(move |status: NonNull<ICAuthorizationStatus>| {
            let granted = unsafe { status.as_ref() } == unsafe { ICAuthorizationStatusAuthorized };
            let id = id_for_block.clone();
            if granted {
                on_main(move || open_session(&id));
            } else {
                update_session(&id, |d| {
                    d.opened = Some(Err("macOS did not allow access to this device's photos \
                                         (System Settings → Privacy & Security)"
                        .into()))
                });
            }
        });
        unsafe { browser.requestContentsAuthorizationWithCompletion(&block) };
    });
}

fn open_session(id: &str) {
    let found = with_main(|m| Some((m.cameras.get(id).cloned()?, m.delegate.clone()?)));
    let Some((camera, delegate)) = found else {
        update_session(id, |d| d.removed = true);
        return;
    };
    unsafe {
        camera.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
    }
    prefer_originals(&camera);
    if unsafe { camera.hasOpenSession() } {
        // Already open — one a locked phone accepted and then refused to
        // list, say. Opened, yes; listed, not necessarily: completion still
        // has to be seen, or inferred by `poll_progress` once it is quiet.
        update_session(id, |d| {
            d.opened = Some(Ok(()));
            d.last_activity = Some(Instant::now());
        });
        return;
    }
    unsafe { camera.requestOpenSession() };
}

fn wait_for_catalog(
    device: &DeviceInfo,
    timeout: Duration,
    on_status: &mut dyn FnMut(OpenStatus),
    cancelled: &dyn Fn() -> bool,
) -> anyhow::Result<()> {
    let id = device.id.as_str();
    let mut deadline = Instant::now() + timeout;
    let mut last_status = Some(OpenStatus::Authorizing);
    let mut last_poll = Instant::now();
    let mut last_retry = Instant::now();
    loop {
        if cancelled() {
            anyhow::bail!("cancelled");
        }
        let mut retry = false;
        let status = {
            let mut s = lock();
            let Some(d) = s.sessions.get_mut(id) else {
                anyhow::bail!("{} was disconnected", device.name);
            };
            if d.removed {
                anyhow::bail!("{} was disconnected", device.name);
            }
            // A phone that refused while locked is asked again every few
            // seconds for as long as it keeps refusing — *not* only once it
            // reports itself unrestricted. An iPhone that has never trusted
            // this Mac stays restricted until it does, and it only shows the
            // "Trust This Computer?" prompt while a session is being
            // requested; waiting for the restriction to lift first was a
            // deadlock where neither side ever moved.
            if d.opened.is_none()
                && d.refused_while_locked
                && last_retry.elapsed() > LOCKED_RETRY_EVERY
            {
                d.refused_while_locked = false;
                last_retry = Instant::now();
                retry = true;
            }
            match &d.opened {
                Some(Err(e)) => anyhow::bail!("could not open {}: {e}", device.name),
                Some(Ok(())) if d.catalog_ready && !d.restricted => return Ok(()),
                Some(Ok(())) if d.restricted => OpenStatus::Locked,
                Some(Ok(())) => OpenStatus::Cataloging(d.percent),
                None if d.restricted || d.refused_while_locked || retry => {
                    OpenStatus::Locked
                }
                None => match last_status {
                    Some(OpenStatus::Authorizing) | None => OpenStatus::Connecting,
                    Some(ref other) => other.clone(),
                },
            }
        };
        if retry {
            on_main({
                let id = id.to_owned();
                move || open_session(&id)
            });
        }
        if status == OpenStatus::Locked {
            // Waiting on a person, not on the device: the clock restarts
            // once they have unlocked it.
            deadline = Instant::now() + timeout;
        } else if Instant::now() > deadline {
            anyhow::bail!("{} did not answer within {:?}", device.name, timeout);
        }
        if last_status.as_ref() != Some(&status) {
            on_status(status.clone());
            last_status = Some(status);
        }
        if last_poll.elapsed() > Duration::from_secs(1) {
            last_poll = Instant::now();
            poll_progress(id.to_owned());
        }
        let guard = lock();
        let _ = shared()
            .changed
            .wait_timeout(guard, Duration::from_millis(250))
            .unwrap_or_else(|e| e.into_inner());
    }
}

fn poll_progress(id: String) {
    on_main(move || {
        let Some(camera) = with_main(|m| m.cameras.get(&id).cloned()) else { return };
        let (percent, restricted) = unsafe {
            (camera.contentCatalogPercentCompleted(), camera.isAccessRestrictedAppleDevice())
        };
        update_session(&id, |d| {
            d.percent = Some(percent as u32).filter(|p| *p <= 100);
            if d.restricted && !restricted {
                d.last_activity = Some(Instant::now());
            }
            d.restricted = restricted;
            // Fallback for a completion message that never arrives (it may
            // have been spent on the empty catalog of a locked phone): the
            // device says 100 % and nothing has moved for a few seconds.
            let quiet = d.last_activity.is_some_and(|t| t.elapsed() > CATALOG_QUIET);
            if matches!(d.opened, Some(Ok(()))) && !restricted && percent >= 100 && quiet {
                d.catalog_ready = true;
            }
        });
    });
}

fn list_files(id: &str, token: u64, timeout: Duration) -> anyhow::Result<Vec<RemoteFile>> {
    let (tx, rx) = mpsc::sync_channel(1);
    let id = id.to_owned();
    on_main(move || {
        let Some(camera) = with_main(|m| m.cameras.get(&id).cloned()) else {
            let _ = tx.send(Err("device was disconnected".to_owned()));
            return;
        };
        let mut files = Vec::new();
        let mut objects = Vec::new();
        let contents = unsafe { camera.contents() }.map_or(0, |c| c.count());
        let media = unsafe { camera.mediaFiles() }.map_or(0, |c| c.count());
        tracing::debug!("listing: {contents} top-level items, {media} media items");
        if let Some(items) = unsafe { camera.mediaFiles() } {
            for item in items.iter() {
                if !item.isKindOfClass(ICCameraFile::class()) {
                    continue;
                }
                // SAFETY: just checked the class.
                let file: Retained<ICCameraFile> = unsafe { Retained::cast_unchecked(item) };
                if let Some(remote) = describe(&file) {
                    files.push(remote);
                    objects.push(file);
                }
            }
        }
        with_main(|m| m.files.insert(token, objects));
        let _ = tx.send(Ok(files));
    });
    rx.recv_timeout(timeout)
        .map_err(|_| anyhow::anyhow!("the device did not list its files within {timeout:?}"))?
        .map_err(|e| anyhow::anyhow!(e))
}

fn describe(file: &ICCameraFile) -> Option<RemoteFile> {
    let mut parts = vec![clean_component(&unsafe { file.name() }?.to_string())?];
    let mut parent = unsafe { file.parentFolder() };
    // Depth-capped: the chain is the device's word, and a cycle in it must
    // not hang the main thread.
    for _ in 0..32 {
        let Some(folder) = parent else { break };
        if let Some(name) = unsafe { folder.name() }.and_then(|n| clean_component(&n.to_string())) {
            parts.push(name);
        }
        parent = unsafe { folder.parentFolder() };
    }
    parts.reverse();
    let size = u64::try_from(unsafe { file.fileSize() }).ok()?;
    let modified =
        to_system_time(unsafe { file.fileModificationDate().or_else(|| file.modificationDate()) });
    let taken = to_system_time(unsafe {
        file.exifCreationDate()
            .or_else(|| file.fileCreationDate())
            .or_else(|| file.creationDate())
    });
    Some(RemoteFile { rel_path: parts.join("/"), size, modified, taken })
}

fn to_system_time(date: Option<Retained<objc2_foundation::NSDate>>) -> Option<std::time::SystemTime> {
    date.map(|d| d.timeIntervalSince1970()).filter(|s| s.is_finite()).map(|secs| {
        if secs >= 0.0 {
            UNIX_EPOCH + Duration::from_secs_f64(secs)
        } else {
            UNIX_EPOCH - Duration::from_secs_f64(-secs)
        }
    })
}

/// One path component as the device named it, made safe to join under a
/// local directory: no separators, no `.`/`..`, nothing empty.
fn clean_component(name: &str) -> Option<String> {
    let cleaned: String =
        name.chars().map(|c| if c == '/' || c == '\\' || c == '\0' { '_' } else { c }).collect();
    let trimmed = cleaned.trim();
    (!trimmed.is_empty() && trimmed != "." && trimmed != "..").then(|| trimmed.to_owned())
}

fn read_chunk(
    token: u64,
    index: usize,
    offset: u64,
    len: u64,
    timeout: Duration,
) -> Result<Vec<u8>, String> {
    let (tx, rx) = mpsc::sync_channel::<Result<Vec<u8>, String>>(1);
    on_main(move || {
        let Some(file) = with_main(|m| m.files.get(&token).and_then(|f| f.get(index).cloned()))
        else {
            let _ = tx.send(Err("the session is closed".to_owned()));
            return;
        };
        let block = RcBlock::new(move |data: *mut NSData, error: *mut NSError| {
            let result = match (unsafe { data.as_ref() }, unsafe { error.as_ref() }) {
                (_, Some(e)) => Err(e.localizedDescription().to_string()),
                (Some(d), None) => Ok(d.to_vec()),
                (None, None) => Err("the device returned nothing".to_owned()),
            };
            let _ = tx.try_send(result);
        });
        unsafe {
            file.requestReadDataAtOffset_length_completion(offset as i64, len as i64, &block)
        };
    });
    rx.recv_timeout(timeout).map_err(|_| format!("no answer within {timeout:?}"))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_path_components_cannot_escape() {
        assert_eq!(clean_component("IMG_0001.HEIC").as_deref(), Some("IMG_0001.HEIC"));
        assert_eq!(clean_component("..").as_deref(), None);
        assert_eq!(clean_component("a/../b").as_deref(), Some("a_.._b"));
        assert_eq!(clean_component("   ").as_deref(), None);
    }
}
