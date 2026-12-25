//! An attached phone or camera as an import source.
//!
//! The import window is built around a *folder*: the medium's records
//! (`.maple_seen.bin`, `.maple_previews.bin`) live at its root, every photo
//! is a path under it, and copying, zooming and the tournament all open
//! files by path. An iPhone over USB has none of that — it is a catalog and
//! a way to ask for bytes ([`maple_device::Session`]).
//!
//! So the device is given a **staging folder** that stands in for it
//! (`config_dir()/.devices/<device-id>/`, see
//! [`maple_state::device_staging_dir`]), with each catalog entry at the
//! path it has on the phone (`DCIM/100APPLE/IMG_0001.HEIC`). Everything
//! downstream keeps working on paths, and three rules keep that folder
//! from becoming a second copy of the camera roll:
//!
//! - **The scan never stages.** The reader pulls each photo into memory,
//!   hashes it and makes its canonical preview — exactly what it does with
//!   a card — and nothing lands on disk. ([`Staging::read`].)
//! - **Everything else stages on demand.** Copying, a zoom and the 1200 px
//!   fit render need a real file, so they call [`ensure_local`] first,
//!   which downloads that one original if it is not there yet.
//! - **Originals are temporary, records are not.** When the last holder of
//!   a [`Staging`] lets go (the window closed, or a new scan replaced it),
//!   the originals it downloaded are deleted. The dotfile records stay, so
//!   the phone remembers what was imported and skipped — and because the
//!   preview cache is keyed by the *catalog's* size and modification time
//!   ([`Staging::key_for`]) rather than by a `stat` of a staged copy, the
//!   next scan of the same phone downloads only photos it has never seen.
//!
//! The folder is **hidden**, and that is load-bearing: `config_dir()` is
//! also the default library directory, and the library scanner adopts any
//! photo it finds under it. When staging was `config_dir()/devices/`, every
//! original downloaded for a copy or a zoom became an `images` row,
//! replicated to the peer, and outlived its file there as a phantom.
//!
//! The active staging is process-wide, like `remote::RemoteBlobs`, because
//! the threads that need it (copy, zoom renderer, preview recovery) are
//! spawned from many places and only ever hold a path.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// How long one chunk of a download may take before the device is presumed
/// gone. Generous: a USB 2 iPhone moves ~30 MB/s, and a chunk is 8 MB.
pub const READ_TIMEOUT: Duration = Duration::from_secs(30);

static ACTIVE: Mutex<Option<Arc<Staging>>> = Mutex::new(None);

/// Bumped whenever the active staging is replaced or dropped, so a scan
/// worker can tell it has been abandoned (window closed, new scan) and stop
/// pulling photos off a phone nobody is looking at any more.
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// Where `device`'s staging folder lives. Stable per device, so its records
/// carry from one import to the next. Under a hidden parent so no library
/// scan can walk into it — see the module docs.
pub fn staging_root(device: &maple_device::DeviceInfo) -> PathBuf {
    maple_state::device_staging_dir().join(&device.id)
}

pub fn generation() -> u64 {
    GENERATION.load(Ordering::SeqCst)
}

/// Make `staging` the source every path-based helper resolves against.
pub fn activate(staging: Arc<Staging>) {
    let previous = lock().replace(staging);
    GENERATION.fetch_add(1, Ordering::SeqCst);
    drop(previous);
}

/// Let go of the active staging. Its originals are deleted once every
/// thread still using it (a copy in flight, say) has finished.
pub fn deactivate() {
    let previous = lock().take();
    GENERATION.fetch_add(1, Ordering::SeqCst);
    drop(previous);
}

/// The active staging, for a thread that is about to use it for a while
/// and must keep its files alive meanwhile (a copy).
pub fn active() -> Option<Arc<Staging>> {
    lock().clone()
}

/// Make sure `path` exists on disk before it is opened.
///
/// A no-op for anything that is not under the active staging folder, so it
/// can be called unconditionally in front of every open of an original.
pub fn ensure_local(path: &Path) -> anyhow::Result<()> {
    let Some(staging) = active() else { return Ok(()) };
    if !path.starts_with(&staging.root) {
        return Ok(());
    }
    staging.ensure_local(path, READ_TIMEOUT)
}

/// Whether `path` belongs to the active device rather than to a folder —
/// for the few operations that would only change a staged copy (rotation).
pub fn is_device_path(path: &Path) -> bool {
    active().is_some_and(|s| path.starts_with(&s.root))
}

fn lock() -> std::sync::MutexGuard<'static, Option<Arc<Staging>>> {
    ACTIVE.lock().unwrap_or_else(|e| e.into_inner())
}

/// One device's catalog laid out under its staging folder.
pub struct Staging {
    root: PathBuf,
    session: maple_device::Session,
    /// Staging path → index into `session.files()`.
    by_path: HashMap<PathBuf, usize>,
    /// Originals this staging downloaded — and only these are deleted when
    /// it goes, so a newer staging of the same phone keeps its own.
    staged: Mutex<Vec<PathBuf>>,
}

impl Staging {
    pub fn new(session: maple_device::Session) -> anyhow::Result<Self> {
        let root = staging_root(session.device());
        std::fs::create_dir_all(&root)?;
        let by_path = session
            .files()
            .iter()
            .enumerate()
            .map(|(i, f)| (root.join(&f.rel_path), i))
            .collect();
        Ok(Self { root, session, by_path, staged: Mutex::new(Vec::new()) })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn device(&self) -> &maple_device::DeviceInfo {
        self.session.device()
    }

    /// The device's photos grouped exactly as a scan of the same files on
    /// disk would group them, at their staging paths — and then put in
    /// **shooting order**.
    ///
    /// Path order is capture order on a camera card, which is what the
    /// folder scan relies on. It is not on an iPhone: photos synced from
    /// iCloud or another device, screenshots and saved images all take
    /// numbers out of sequence, the counter wraps at 9999, and a month
    /// folder ends up holding `IMG_0942` beside `IMG_7631`. Shooting order
    /// is what the user expects (it is how the phone shows them) and what
    /// session detection needs, since it only compares neighbours.
    pub fn groups(&self) -> Vec<maple_import::ImageGroup> {
        let files = self
            .session
            .files()
            .iter()
            .map(|f| maple_import::ImageFile { path: self.root.join(&f.rel_path), size: f.size })
            .filter(|f| maple_import::is_supported_image(&f.path))
            .collect();
        let mut groups = maple_import::group_files(files);
        let taken = |g: &maple_import::ImageGroup| {
            self.by_path.get(&g.display.path).and_then(|&i| self.session.files()[i].taken)
        };
        sort_by_taken(&mut groups, taken);
        groups
    }

    /// The preview-cache key for `path`, from the catalog — no file needed.
    pub fn key_for(&self, path: &Path) -> Option<maple_import::PreviewKey> {
        let f = &self.session.files()[*self.by_path.get(path)?];
        Some(maple_import::PreviewKey::new(f.rel_path.clone(), f.size, f.modified?))
    }

    /// Read `path` straight off the device into memory.
    pub fn read(&self, path: &Path, timeout: Duration) -> anyhow::Result<Vec<u8>> {
        let index = self.index_of(path)?;
        maple_import::read_metrics::measure(|| self.session.read(index, timeout))
    }

    /// Download `path` into the staging folder unless it is already there.
    pub fn ensure_local(&self, path: &Path, timeout: Duration) -> anyhow::Result<()> {
        let index = self.index_of(path)?;
        let remote = &self.session.files()[index];
        if std::fs::metadata(path).is_ok_and(|m| m.len() == remote.size) {
            return Ok(());
        }
        let bytes = maple_import::read_metrics::measure(|| self.session.read(index, timeout))?;
        let dir = path.parent().ok_or_else(|| anyhow::anyhow!("no parent: {}", path.display()))?;
        std::fs::create_dir_all(dir)?;
        // A unique dot-prefixed scratch name: two threads may fetch the same
        // photo at once (a zoom and a copy), and neither must ever see the
        // other's half-written file under the real name.
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let tmp = dir.join(format!(
            ".{}.{}.part",
            path.file_name().and_then(|n| n.to_str()).unwrap_or("photo"),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&tmp, &bytes)?;
        // The phone's own timestamp, so a copy into the library carries the
        // capture-era mtime rather than the moment it crossed the cable.
        if let Some(modified) = remote.modified
            && let Ok(f) = std::fs::File::options().write(true).open(&tmp)
        {
            let _ = f.set_modified(modified);
        }
        std::fs::rename(&tmp, path)?;
        self.staged.lock().unwrap_or_else(|e| e.into_inner()).push(path.to_path_buf());
        Ok(())
    }

    fn index_of(&self, path: &Path) -> anyhow::Result<usize> {
        self.by_path
            .get(path)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("{} is not on {}", path.display(), self.device().name))
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        let staged = std::mem::take(self.staged.get_mut().unwrap_or_else(|e| e.into_inner()));
        if staged.is_empty() {
            return;
        }
        let root = self.root.clone();
        // Off whichever thread dropped it last — that may be the UI thread.
        std::thread::spawn(move || {
            let n = staged.len();
            for path in &staged {
                let _ = std::fs::remove_file(path);
            }
            remove_empty_dirs(&root);
            tracing::debug!("removed {n} staged originals under {}", root.display());
        });
    }
}

/// Order groups by capture time, oldest first. Groups the device gave no
/// date go last, and equal times (a burst, to the second) keep path order,
/// which within one burst *is* shooting order.
fn sort_by_taken(
    groups: &mut [maple_import::ImageGroup],
    taken: impl Fn(&maple_import::ImageGroup) -> Option<std::time::SystemTime>,
) {
    groups.sort_by_cached_key(|g| (taken(g).is_none(), taken(g), g.display.path.clone()));
}

/// Remove directories left empty under `root` (not `root` itself, which
/// holds the records).
fn remove_empty_dirs(root: &Path) {
    let Ok(entries) = std::fs::read_dir(root) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if entry.file_type().is_ok_and(|t| t.is_dir()) {
            remove_empty_dirs(&path);
            let _ = std::fs::remove_dir(&path); // fails unless empty, by design
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn photos_sort_by_capture_time_not_filename() {
        use std::time::{Duration, UNIX_EPOCH};
        let group = |name: &str| maple_import::ImageGroup {
            display: maple_import::ImageFile { path: PathBuf::from(name), size: 1 },
            companions: Vec::new(),
        };
        // Filename order: 0001, 0942, 7631, 9999. Shooting order differs:
        // 7631 was taken first, 0942 and 9999 share a second (a burst).
        let mut groups = vec![
            group("DCIM/202509_a/IMG_0001.HEIC"),
            group("DCIM/202509_a/IMG_0942.HEIC"),
            group("DCIM/202509_a/IMG_7631.HEIC"),
            group("DCIM/202509_a/IMG_9999.HEIC"),
        ];
        let at = |s| Some(UNIX_EPOCH + Duration::from_secs(s));
        sort_by_taken(&mut groups, |g| match g.display.path.to_str().unwrap() {
            p if p.ends_with("7631.HEIC") => at(100),
            p if p.ends_with("0942.HEIC") => at(200),
            p if p.ends_with("9999.HEIC") => at(200),
            _ => None, // undated
        });
        let names: Vec<_> =
            groups.iter().map(|g| g.display.path.file_name().unwrap().to_owned()).collect();
        assert_eq!(names, ["IMG_7631.HEIC", "IMG_0942.HEIC", "IMG_9999.HEIC", "IMG_0001.HEIC"]);
    }

    #[test]
    fn empty_dirs_go_and_records_stay() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("DCIM/100APPLE")).unwrap();
        std::fs::create_dir_all(root.join("DCIM/101APPLE")).unwrap();
        std::fs::write(root.join("DCIM/101APPLE/IMG_0001.HEIC"), b"x").unwrap();
        std::fs::write(root.join(".maple_seen.bin"), b"record").unwrap();

        remove_empty_dirs(root);

        assert!(!root.join("DCIM/100APPLE").exists());
        assert!(root.join("DCIM/101APPLE/IMG_0001.HEIC").exists());
        assert!(root.join(".maple_seen.bin").exists());
    }
}
