//! maple-device — photos on attached cameras and phones that are not volumes.
//!
//! An iPhone over USB is never mounted: it speaks PTP, and on macOS the only
//! supported way in is ImageCaptureCore, the framework behind Image
//! Capture.app. Cameras in PTP mode arrive the same way, so this is a
//! "device" source rather than an "iPhone" one.
//!
//! The API is deliberately small and **blocking**, so it fits the workspace's
//! `std::thread` model: [`start_watching`] once, [`devices`] whenever a
//! picker wants a list, then [`Session::open`] and [`Session::read`] from a
//! worker thread. Everything platform-specific stays behind it — callers see
//! no Objective-C, no run loop and no callbacks.
//!
//! On platforms without a backend every call reports no devices, so callers
//! need no `cfg` of their own.

use std::time::{Duration, SystemTime};

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
use macos as backend;

#[cfg(not(target_os = "macos"))]
mod stub;
#[cfg(not(target_os = "macos"))]
use stub as backend;

/// An attached device that holds photos.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    /// Stable across reconnects of the same device — safe to name a
    /// directory after (it is already sanitised to `[A-Za-z0-9_-]`).
    pub id: String,
    /// What the user called it ("Philipp's iPhone").
    pub name: String,
}

/// One file in a device's catalog.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteFile {
    /// Path inside the device, `/`-separated, e.g. `DCIM/100APPLE/IMG_0001.HEIC`.
    /// Stable across sessions, which is what lets a rescan recognise it.
    pub rel_path: String,
    pub size: u64,
    /// The device's own modification time — stable across sessions, unlike
    /// the mtime of any copy made of the file.
    pub modified: Option<SystemTime>,
    /// When the photo was taken, as the device's catalog reports it (EXIF
    /// first). What a phone's photos have to be ordered by: its filenames
    /// are not in shooting order (see `maple-ui`'s `device_source`).
    pub taken: Option<SystemTime>,
}

/// Where opening a session has got to, for a status line.
#[derive(Clone, Debug, PartialEq)]
pub enum OpenStatus {
    /// Asking macOS for permission to read the device's contents.
    Authorizing,
    /// Session requested, device not answering yet.
    Connecting,
    /// An iPhone that is locked, or has not yet been told to trust this
    /// computer. Nothing can be read until the user acts on the phone.
    Locked,
    /// Reading the device's catalog, with a percentage when it reports one.
    Cataloging(Option<u32>),
}

/// Start noticing devices being attached and detached. Idempotent; call it
/// early (the first enumeration takes a moment) and from any thread.
pub fn start_watching() {
    backend::start_watching();
}

/// The devices attached right now. Empty until [`start_watching`] has had a
/// moment, and always empty on platforms without a backend.
pub fn devices() -> Vec<DeviceInfo> {
    backend::devices()
}

/// Bumped whenever [`devices`] would answer differently, so a UI can poll
/// cheaply and only rebuild on change.
pub fn generation() -> u64 {
    backend::generation()
}

/// An open session on one device: its catalog, and reads against it.
///
/// `Send + Sync` — every platform call is marshalled to wherever the
/// platform needs it. Dropping it closes the session.
pub struct Session {
    inner: backend::Session,
}

impl Session {
    /// Open `id` and wait for its complete catalog.
    ///
    /// Blocks — call it from a worker thread, never the UI thread (on macOS
    /// the UI thread is the one that has to answer). `on_status` is called
    /// from this thread as the open progresses; `cancelled` is polled and
    /// ends the wait early. `timeout` bounds the wait for anything *except*
    /// a locked phone, which waits for the user for as long as `cancelled`
    /// allows.
    pub fn open(
        id: &str,
        timeout: Duration,
        on_status: &mut dyn FnMut(OpenStatus),
        cancelled: &dyn Fn() -> bool,
    ) -> anyhow::Result<Self> {
        backend::Session::open(id, timeout, on_status, cancelled).map(|inner| Self { inner })
    }

    pub fn device(&self) -> &DeviceInfo {
        self.inner.device()
    }

    /// Every file in the catalog, in the device's own order.
    pub fn files(&self) -> &[RemoteFile] {
        self.inner.files()
    }

    /// Read the whole of `files()[index]` into memory.
    ///
    /// Each chunk is given `timeout`; a device unplugged mid-read surfaces as
    /// an error here rather than a hang.
    pub fn read(&self, index: usize, timeout: Duration) -> anyhow::Result<Vec<u8>> {
        self.inner.read(index, timeout)
    }
}

/// Turn a platform identifier into something safe as a directory name.
pub(crate) fn sanitise_id(raw: &str) -> String {
    let s: String = raw
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    if s.is_empty() { "device".to_owned() } else { s }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitised_ids_are_safe_directory_names() {
        assert_eq!(sanitise_id("00008110-001A2B3C4D5E801E"), "00008110-001A2B3C4D5E801E");
        assert_eq!(sanitise_id("../etc/passwd"), "___etc_passwd");
        assert_eq!(sanitise_id(""), "device");
    }
}
