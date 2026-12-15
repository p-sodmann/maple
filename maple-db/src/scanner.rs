//! Background library scanner.
//!
//! Runs in a dedicated OS thread and wakes up every [`SCAN_INTERVAL`] seconds
//! to reconcile the library directory with the database:
//!
//! * Files in the DB that no longer exist on disk → marked `missing`.
//! * Files marked `missing` that have reappeared → marked `present`.
//! * Image groups found on disk that have no DB record → hashed and inserted.
//! * An unclaimed RAW arriving beside a known display → verified and linked.
//!
//! The scan uses [`scan_grouped_excluding`] so that application-internal
//! subdirectories (`aligned_faces`, `.thumbcache`, any hidden dir) are never
//! accidentally ingested as user photos. Folders that are not internal by
//! *name* but must still never be adopted — an attached phone's staging
//! folder, which holds downloads rather than photographs — are excluded by
//! absolute path through [`LibraryScanner::exclude_root`]. `maple-ui` knows
//! where those live; this crate must not depend on it to find out.
//!
//! # Telling somebody
//!
//! A scan that changes the library and says nothing leaves whatever is on
//! screen wrong until the app is restarted — drop photos into `library_dir`
//! with the window open and the grid keeps showing what it read at startup.
//! [`LibraryScanner::on_change`] is the hook that closes that; `maple-ui`
//! points it at the grid. It fires **only when a scan actually changed
//! something**, because it runs every 60 seconds forever and a UI that
//! re-read the library that often for no reason would be worse than a stale
//! one.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use maple_import::{content_hash, scan_grouped_excluding};

use maple_import::ImageGroup;

use crate::{Database, ImageStatus, ThumbnailCache};

/// Called after a scan that changed the library.
///
/// Runs on the scanner thread, so a UI caller must marshal
/// (`slint::Weak::upgrade_in_event_loop`).
pub type LibraryChanged = Arc<dyn Fn() + Send + Sync>;

const SCAN_INTERVAL: Duration = Duration::from_secs(60);

/// Subdirectory names inside `library_dir` that the scanner never ingests.
const EXCLUDED_DIRS: &[&str] = &["aligned_faces", ".thumbcache"];

/// Serialize filesystem reconciliation and moves on the same open library.
///
/// Clone the path lock and release the database mutex *before* waiting.
/// The current operation may need the database to finish. The closure can
/// take short database locks, but must not re-enter this function. Call it
/// from a worker thread, since a scan can spend a long time hashing files.
pub fn with_library_paths<T>(db: &Mutex<Database>, operation: impl FnOnce() -> T) -> T {
    let paths = crate::lock_db(db).library_paths.clone();
    // The mutex protects no data of its own. A panic must not disable later scans.
    let _guard = paths.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    operation()
}

pub struct LibraryScanner {
    db: Arc<Mutex<Database>>,
    library_dir: PathBuf,
    cache: Option<Arc<ThumbnailCache>>,
    on_change: Option<LibraryChanged>,
    /// Absolute folders never adopted, wherever they fall under `library_dir`.
    excluded_roots: Vec<PathBuf>,
    /// Woken after a scan inserts rows, so their metadata gets filled.
    metadata: Option<crate::worker::Waker>,
}

impl LibraryScanner {
    pub fn new(
        db: Arc<Mutex<Database>>,
        library_dir: PathBuf,
        cache: Option<Arc<ThumbnailCache>>,
    ) -> Self {
        Self { db, library_dir, cache, on_change: None, excluded_roots: Vec::new(), metadata: None }
    }

    /// Never adopt anything under `root`, should it lie inside `library_dir`.
    ///
    /// For an attached device's staging folder: the originals in it are
    /// downloads the import deletes again, and a scanner that inserted them
    /// minted a row per download, stamped it, replicated it, and left every
    /// peer listing it as `present` long after the file was gone here.
    /// Harmless when `root` is not under the library at all.
    pub fn exclude_root(mut self, root: PathBuf) -> Self {
        self.excluded_roots.push(root);
        self
    }

    fn is_excluded(&self, path: &std::path::Path) -> bool {
        self.excluded_roots.iter().any(|root| path.starts_with(root))
    }

    /// Run `hook` after a scan inserts, relinks or changes the status of an image.
    pub fn on_change(mut self, hook: LibraryChanged) -> Self {
        self.on_change = Some(hook);
        self
    }

    /// Wake the library's metadata filler after a scan inserts rows. The
    /// filler is what fills in `taken_at`, and it reports its own change.
    pub fn metadata_filler(mut self, filler: crate::worker::Waker) -> Self {
        self.metadata = Some(filler);
        self
    }

    /// Scan every [`SCAN_INTERVAL`] until stopped. A wake scans at once.
    pub fn spawn(self) -> std::io::Result<crate::worker::WorkerHandle> {
        crate::worker::WorkerHandle::spawn("maple-library-scanner", move |stop| {
            tracing::info!("Library scanner started, monitoring {}", self.library_dir.display());
            while stop.wait(SCAN_INTERVAL) != crate::worker::Wake::Stopped {
                self.run_scan();
            }
            tracing::info!("Library scanner stopped");
        })
    }

    /// Reconcile the library directory against the database, once.
    ///
    /// Public so a test outside this crate can assert what a scan does *not*
    /// do — the failure mode worth guarding is a file the scanner adopts as a
    /// photograph nobody claimed, and that only shows up by running one.
    pub fn run_scan(&self) {
        self.scan_with_snapshot_hook(|| {});
    }

    fn scan_with_snapshot_hook(&self, after_snapshot: impl FnOnce()) {
        let changes = with_library_paths(&self.db, || self.reconcile(after_snapshot));
        // Release the path lock before starting more work or invoking callers.
        let Some((inserted, updated)) = changes else { return };
        // Publish after a complete reconciliation only: an aborted pass has
        // not looked at the disk, so it has nothing to say about it.
        match crate::lock_db(&self.db).publish_holdings() {
            Ok(report) if report.published > 0 => {
                tracing::debug!("Library scan: published {} file holdings", report.published)
            }
            Ok(_) => {}
            Err(e) => tracing::warn!("Library scan: cannot publish file holdings: {e:#}"),
        }
        if inserted > 0
            && let Some(filler) = &self.metadata
        {
            filler.wake();
        }

        // Last, and only if the library really moved: this runs every minute
        // for the life of the process, and the whole point of counting rather
        // than notifying unconditionally is that an idle library costs the UI
        // nothing at all.
        if inserted > 0 || updated > 0 {
            if let Some(hook) = &self.on_change {
                hook();
            }
        }
    }

    fn reconcile(&self, after_snapshot: impl FnOnce()) -> Option<(usize, usize)> {
        let dir = &self.library_dir;
        if !dir.is_dir() {
            tracing::debug!(
                "Library dir {} does not exist yet, skipping scan",
                dir.display()
            );
            return None;
        }

        tracing::info!("Library scan: reconciling {}", dir.display());

        // ── 1. Load all DB records ───────────────────────────────
        let db_records = match crate::lock_db(&self.db).all_paths() {
            Ok(records) => records,
            Err(err) => {
                tracing::warn!("Library scan aborted: cannot read library paths: {err}");
                return None;
            }
        };
        // An interrupted move may have reached disk but not SQLite. Do not
        // mark the source missing or adopt its destination as a new image.
        let protected = match crate::lock_db(&self.db).pending_move_paths() {
            Ok(paths) => paths,
            Err(err) => {
                tracing::warn!("Library scan aborted: cannot read pending moves: {err}");
                return None;
            }
        };
        // A crash between copy and registration can leave differently
        // suffixed members (photo_1.jpg and photo.raf). The import plan
        // owns that association until retry verifies the source files.
        let pending_copies = match crate::lock_db(&self.db).pending_copy_paths() {
            Ok(paths) => paths,
            Err(err) => {
                tracing::warn!("Library scan aborted: cannot read import receipts: {err}");
                return None;
            }
        };
        after_snapshot();
        // Both path columns, deliberately. A row's *status* is decided by its
        // display file alone (step 3 below), but a companion this library
        // already claims must never look like a file nobody claims — step 4
        // inserts one of those as a photograph of its own, and since a raw
        // groups as its own `ImageGroup` the duplicate then stamps and
        // replicates. See `Database::all_paths`.
        // A value is present only for a display eligible to gain a RAW.
        let mut claimed = HashMap::with_capacity(db_records.len());
        for (path, _, hash, raw) in &db_records {
            claimed.insert(path, hash.as_ref().filter(|_| raw.is_none()));
            if let Some(raw) = raw {
                claimed.insert(raw, None);
            }
        }

        // ── 2. Scan library directory, skipping internal subdirs ──
        let mut groups = match scan_grouped_excluding(dir, EXCLUDED_DIRS) {
            Ok(g) => g,
            Err(e) => {
                tracing::warn!("Library scan aborted: incomplete disk snapshot of {}: {e:#}", dir.display());
                return None;
            }
        };
        groups.retain(|g| !self.is_excluded(&g.display.path));
        // A newly arrived JPEG can make yesterday's standalone RAW a
        // companion in today's grouping. Its own row is still present.
        let found_paths: HashSet<_> = groups
            .iter()
            .flat_map(|g| std::iter::once(&g.display).chain(&g.companions))
            .map(|file| &file.path)
            .collect();

        // ── 3. Reconcile DB records against disk ─────────────────
        let mut updated = 0usize;
        for (path, status, hash, _) in &db_records {
            if protected.contains(path) {
                continue;
            }
            let on_disk = found_paths.contains(path);
            match (on_disk, status) {
                (false, ImageStatus::Present) => {
                    tracing::info!("Library scan: marking missing {}", path.display());
                    if let (Some(cache), Some(hash)) = (&self.cache, hash) {
                        if let Err(e) = cache.remove(hash) {
                            tracing::warn!(
                                "Library scan: failed to evict thumbnail for {}: {e}",
                                path.display()
                            );
                        }
                    }
                    match crate::lock_db(&self.db).mark_missing(path) {
                        Ok(()) => updated += 1,
                        Err(e) => tracing::warn!(
                            "Library scan: failed to mark missing {}: {e}",
                            path.display()
                        ),
                    }
                }
                (true, ImageStatus::Missing) => {
                    tracing::info!("Library scan: marking present {}", path.display());
                    match crate::lock_db(&self.db).mark_present(path) {
                        Ok(()) => updated += 1,
                        Err(e) => tracing::warn!(
                            "Library scan: failed to mark present {}: {e}",
                            path.display()
                        ),
                    }
                }
                _ => {}
            }
        }

        // ── 4. Insert newly discovered groups ─────────────────────
        let mut inserted = 0usize;
        let group_count = groups.len();
        for group in groups {
            if protected.contains(&group.display.path) {
                continue;
            }
            if let Some(&unpaired) = claimed.get(&group.display.path) {
                // A JPEG can be indexed a scan before its negative arrives.
                // Keep existing pairs and independent RAWs intact. Ambiguous
                // groups need manual review, never a guess about ownership.
                if let [raw] = group.companions.as_slice()
                    && maple_import::is_raw_format(&raw.path)
                    && !maple_import::is_raw_format(&group.display.path)
                    && !claimed.contains_key(&raw.path)
                    && !protected.contains(&raw.path)
                    && !pending_copies.contains(&raw.path)
                    && !pending_copies.contains(&group.display.path)
                    && let Some(hash) = unpaired
                {
                    match self.attach_companion(&group.display.path, hash, &raw.path) {
                        Ok(true) => updated += 1,
                        Ok(false) => {}
                        Err(e) => tracing::warn!("Cannot attach {}: {e:#}", raw.path.display()),
                    }
                }
                continue;
            }
            let (display_path, (size, raw_path)) = group_map_entry(group);
            if raw_path.as_ref().is_some_and(|p| protected.contains(p)) {
                continue;
            }
            // Only a verified import retry may fold an existing standalone
            // RAW into a display. Never give one file two owners.
            let raw = raw_path.filter(|p| {
                !claimed.contains_key(p)
                    && !pending_copies.contains(p)
                    && !pending_copies.contains(&display_path)
            });
            match content_hash(&display_path) {
                Ok(hash) => {
                    let result = crate::lock_db(&self.db).insert_image_with_raw(
                        &display_path,
                        &hash,
                        size,
                        raw.as_deref(),
                    );
                    if let Err(e) = result {
                        tracing::warn!(
                            "Library scan: failed to insert {}: {e}",
                            display_path.display()
                        );
                    } else {
                        inserted += 1;
                    }
                }
                Err(e) => {
                    tracing::warn!(
                        "Library scan: failed to hash {}: {e}",
                        display_path.display()
                    );
                }
            }
        }

        tracing::info!(
            "Library scan complete: {} DB records, {} groups on disk, {} newly inserted",
            db_records.len(),
            group_count,
            inserted,
        );

        Some((inserted, updated))
    }

    fn attach_companion(
        &self,
        display: &std::path::Path,
        expected: &[u8; 32],
        raw: &std::path::Path,
    ) -> anyhow::Result<bool> {
        // Replacing a display in place must not attach a new negative to the
        // old identity. Hash outside the database mutex.
        if content_hash(display)? != *expected {
            return Ok(false);
        }
        let db = crate::lock_db(&self.db);
        let (rev, device) = db.stamp()?;
        let changed = db.conn.execute(
            "UPDATE images SET raw_path = ?1, rev = ?2, rev_dev = ?3
             WHERE path = ?4 AND hash = ?5 AND locality = 'local' AND raw_path IS NULL
               AND NOT EXISTS (SELECT 1 FROM images WHERE locality = 'local'
                               AND (path = ?1 OR raw_path IN (?1, ?4)))
               AND NOT EXISTS (SELECT 1 FROM pending_moves WHERE
                               old_path IN (?1, ?4) OR old_raw IN (?1, ?4) OR
                               new_path IN (?1, ?4) OR new_raw IN (?1, ?4))",
            rusqlite::params![crate::path_to_db(raw), rev, device, crate::path_to_db(display), expected],
        )?;
        Ok(changed == 1)
    }
}

/// Convert an [`ImageGroup`] into the `(display_path, (size, raw_path))` entry
/// used when registering newly discovered files.
///
/// Only the first companion is stored in `raw_path` — the DB schema currently
/// has a single `raw_path TEXT` column.  When more than one companion is present
/// a warning is emitted so the data loss is never silent.  A schema migration
/// (separate `companions` table) will be needed before multi-companion support
/// (XMP sidecars, DNG+JPG) can land.
fn group_map_entry(g: ImageGroup) -> (PathBuf, (u64, Option<PathBuf>)) {
    if g.companions.len() > 1 {
        tracing::warn!(
            "{} has {} companions; only '{}' will be stored as raw_path — \
             remaining companions are dropped (schema supports one companion per image)",
            g.display.path.display(),
            g.companions.len(),
            g.companions[0].path.display(),
        );
    }
    let raw = g.companions.into_iter().next().map(|c| c.path);
    (g.display.path, (g.display.size, raw))
}

#[cfg(test)]
mod tests {
    use super::*;
    use maple_import::ImageFile;
    use std::sync::atomic::Ordering;

    /// A library dir with one real photo in it, plus a database holding both
    /// that photo and one relayed from another device.
    fn library_with_a_remote_row() -> (tempfile::TempDir, Arc<Mutex<Database>>, [u8; 32]) {
        let dir = tempfile::tempdir().expect("tempdir");
        let lib = dir.path().join("library");
        std::fs::create_dir_all(&lib).expect("library dir");
        let local = lib.join("mine.jpg");
        std::fs::write(&local, b"\xff\xd8\xffnot-really-a-jpeg").expect("write");

        let db = Database::open(&dir.path().join("library.db")).expect("open");
        let local_hash = content_hash(&local).expect("hash");
        db.insert_image(&local, &local_hash, 4).expect("insert local");

        // The remote row: `path` is the *master's*, which is exactly why the
        // scanner must not look for it on this disk.
        let remote_hash = [0x5Au8; 32];
        db.conn
            .execute(
                "INSERT INTO images(path, hash, file_size, added_at, status, filename,
                                    guid, rev, rev_dev, locality, origin_device)
                 VALUES ('/workstation/photos/theirs.jpg', ?1, 9, 100, 'present',
                         'theirs.jpg', 'guid-remote', 1, 'dev-master', 'remote', 'dev-master')",
                rusqlite::params![remote_hash.as_slice()],
            )
            .expect("insert remote");

        (dir, Arc::new(Mutex::new(db)), remote_hash)
    }

    #[test]
    fn active_snapshot_blocks_moves_but_leaves_the_database_available() {
        use std::sync::mpsc;

        let (dir, db, _) = library_with_a_remote_row();
        let library = dir.path().join("library");
        let scanner = LibraryScanner::new(db.clone(), library.clone(), None);
        let (snapshot, ready) = mpsc::channel();
        let (resume, paused) = mpsc::channel();
        let timeout = Duration::from_secs(5);
        let scan = std::thread::spawn(move || {
            scanner.scan_with_snapshot_hook(|| {
                snapshot.send(()).unwrap();
                paused.recv_timeout(timeout).unwrap();
            });
        });
        ready.recv_timeout(timeout).unwrap();
        let paths = db.try_lock().expect("snapshot released SQLite").library_paths.clone();
        assert!(matches!(paths.try_lock(), Err(std::sync::TryLockError::WouldBlock)));

        let (starting, started) = mpsc::channel();
        let (entered, moving) = mpsc::channel();
        let worker_db = db.clone();
        let worker = std::thread::spawn(move || {
            starting.send(()).unwrap();
            with_library_paths(&worker_db, || entered.send(()).unwrap());
        });
        started.recv_timeout(timeout).unwrap();
        assert_eq!(
            moving.recv_timeout(Duration::from_millis(100)),
            Err(mpsc::RecvTimeoutError::Timeout),
        );
        assert!(db.try_lock().is_ok(), "a waiting move must not hold SQLite");
        resume.send(()).unwrap();
        moving.recv_timeout(timeout).unwrap();
        scan.join().unwrap();
        worker.join().unwrap();
    }

    #[test]
    fn a_panicking_move_does_not_disable_future_scans_or_lock_change_hooks() {
        let (dir, db, _) = library_with_a_remote_row();
        let library = dir.path().join("library");
        let other = db.clone();
        assert!(std::thread::spawn(move || {
            with_library_paths(&other, || panic!("interrupted move"));
        }).join().is_err());

        std::fs::remove_file(library.join("mine.jpg")).unwrap();
        let (sent, notified) = std::sync::mpsc::channel();
        let hook_db = db.clone();
        let scanner = LibraryScanner::new(db, library, None).on_change(Arc::new(move || {
            with_library_paths(&hook_db, || sent.send(()).unwrap());
        }));
        let scan = std::thread::spawn(move || scanner.run_scan());
        notified.recv_timeout(Duration::from_secs(5)).unwrap();
        scan.join().unwrap();
    }

    #[test]
    fn a_scan_that_inserts_rows_wakes_the_one_metadata_filler() {
        let dir = tempfile::tempdir().unwrap();
        let library = dir.path().join("library");
        std::fs::create_dir(&library).unwrap();
        let db = Arc::new(Mutex::new(crate::Database::open(&dir.path().join("l.db")).unwrap()));
        let (filled, notified) = std::sync::mpsc::channel();
        let filler = crate::spawn_metadata_filler(
            db.clone(),
            Some(Arc::new(move || {
                let _ = filled.send(());
            })),
        )
        .unwrap();
        // Nothing to fill yet, so the first pass reports nothing.
        assert!(notified.recv_timeout(Duration::from_millis(200)).is_err());

        std::fs::write(library.join("new.jpg"), b"not much of a photo").unwrap();
        LibraryScanner::new(db.clone(), library, None)
            .metadata_filler(filler.waker())
            .run_scan();
        notified.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(crate::lock_db(&db).records_needing_metadata().unwrap().is_empty());

        let mut filler = filler;
        filler.stop();
        assert!(filler.join_until(std::time::Instant::now() + Duration::from_secs(5)));
    }

    #[test]
    fn losing_the_library_after_the_database_snapshot_leaves_rows_and_thumbnails_intact() {
        let (dir, db, _) = library_with_a_remote_row();
        let library = dir.path().join("library");
        let offline = dir.path().join("offline");
        let hash = content_hash(&library.join("mine.jpg")).unwrap();
        let cache = Arc::new(ThumbnailCache::open(&dir.path().join("thumbs")).unwrap());
        cache.insert(&hash, b"thumbnail").unwrap();
        let (mut scanner, calls) = counting(db.clone(), library.clone());
        scanner.cache = Some(cache.clone());
        let before = crate::lock_db(&db).all_paths().unwrap();
        let new_photo = library.join("new.jpg");
        std::fs::write(&new_photo, b"new").unwrap();

        scanner.scan_with_snapshot_hook(|| std::fs::rename(&library, &offline).unwrap());
        assert_eq!(crate::lock_db(&db).all_paths().unwrap(), before);
        assert!(cache.get(&hash).is_some());
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        std::fs::rename(&offline, &library).unwrap();
        scanner.run_scan();
        assert!(crate::lock_db(&db).image_id_for_path(&new_photo).unwrap().is_some());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn incomplete_path_snapshot_aborts_reconciliation() {
        let (dir, db, _) = library_with_a_remote_row();
        let lib = dir.path().join("library");
        let new_photo = lib.join("new.jpg");
        std::fs::write(&new_photo, b"new photo").unwrap();
        // A BLOB cannot be read as a text path. Dropping this row would
        // make the scanner reconcile against an incomplete snapshot.
        crate::lock_db(&db).conn.execute(
            "UPDATE images SET raw_path = x'ff' WHERE locality = 'local'", [],
        ).unwrap();
        LibraryScanner::new(db.clone(), lib, None).run_scan();
        let guard = crate::lock_db(&db);
        assert!(guard.image_id_for_path(&new_photo).unwrap().is_none());
        assert!(guard.all_paths().is_err());
    }

    /// The whole point of the `all_paths` filter: a relayed photo has no file
    /// here, and a scanner that reconciled it would blank the grid one minute
    /// after it filled — and evict the thumbnail that made it usable.
    #[test]
    fn a_remote_row_survives_repeated_scans() {
        let (dir, db, remote_hash) = library_with_a_remote_row();
        let cache = Arc::new(
            ThumbnailCache::open(&dir.path().join("thumbs")).expect("thumbnail cache"),
        );
        cache.insert(&remote_hash, b"webp-bytes").expect("seed cache");

        let scanner = LibraryScanner::new(
            db.clone(),
            dir.path().join("library"),
            Some(cache.clone()),
        );
        scanner.run_scan();
        scanner.run_scan();

        let (status, locality): (String, String) = db
            .lock()
            .unwrap()
            .conn
            .query_row(
                "SELECT status, locality FROM images WHERE guid = 'guid-remote'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .expect("the remote row is still there");
        assert_eq!(status, "present", "a relayed photo is not a missing photo");
        assert_eq!(locality, "remote");
        assert!(
            cache.get(&remote_hash).is_some(),
            "its thumbnail must not have been evicted"
        );
    }

    /// ...while a local row that really did vanish is still reconciled.
    #[test]
    fn a_local_row_whose_file_vanished_is_still_marked_missing() {
        let (dir, db, _) = library_with_a_remote_row();
        std::fs::remove_file(dir.path().join("library/mine.jpg")).expect("delete");

        LibraryScanner::new(db.clone(), dir.path().join("library"), None).run_scan();

        let status: String = db
            .lock()
            .unwrap()
            .conn
            .query_row(
                "SELECT status FROM images WHERE filename = 'mine.jpg'",
                [],
                |r| r.get(0),
            )
            .expect("row");
        assert_eq!(status, "missing");
    }

    #[test]
    fn late_raw_reaches_the_peer_once_without_a_metadata_edit() {
        let temp = tempfile::tempdir().unwrap();
        let library = temp.path().join("library");
        std::fs::create_dir(&library).unwrap();
        let display = library.join("photo.jpg");
        let raw = library.join("photo.raf");
        std::fs::write(&display, b"display").unwrap();
        let db = Arc::new(Mutex::new(Database::open(&temp.path().join("local.db")).unwrap()));
        let peer = Database::open(&temp.path().join("peer.db")).unwrap();
        let (scanner, changes) = counting(db.clone(), library);
        scanner.run_scan();
        let first = crate::lock_db(&db).collect_changes(0, 100).unwrap();
        peer.apply_batch(&first).unwrap();

        std::fs::write(&raw, b"negative").unwrap();
        std::fs::write(&display, b"changed").unwrap();
        scanner.run_scan();
        assert_eq!(changes.load(Ordering::SeqCst), 1);
        std::fs::write(&display, b"display").unwrap();
        scanner.run_scan();
        scanner.run_scan();
        assert_eq!(changes.load(Ordering::SeqCst), 2);
        let next = crate::lock_db(&db).collect_changes(first.next_rev, 100).unwrap();
        assert_eq!(peer.apply_batch(&next).unwrap().updated, 1);
        assert_eq!(peer.originals_to_fetch(10).unwrap()[0].raw_filename.as_deref(), Some("photo.raf"));
        assert_eq!(crate::lock_db(&db).all_paths().unwrap().len(), 1);
    }

    #[test]
    fn pending_raw_cannot_be_claimed_by_an_unrelated_same_stem_display() {
        for already_indexed in [false, true] {
            let temp = tempfile::tempdir().unwrap();
            let library = temp.path().join("library");
            std::fs::create_dir(&library).unwrap();
            let other = library.join("photo.jpg");
            let display = library.join("photo_1.jpg");
            let raw = library.join("photo.raf");
            std::fs::write(&other, b"other").unwrap();
            let db = Arc::new(Mutex::new(Database::open(&temp.path().join("local.db")).unwrap()));
            let scanner = LibraryScanner::new(db.clone(), library.clone(), None);
            if already_indexed {
                scanner.run_scan();
            }
            std::fs::write(&display, b"display").unwrap();
            std::fs::write(&raw, b"negative").unwrap();
            crate::lock_db(&db).record_import_copy(
                &library, "", "{original}", &temp.path().join("photo.raf"), &raw,
            ).unwrap();
            scanner.run_scan();
            scanner.run_scan();
            let guard = crate::lock_db(&db);
            assert!(guard.all_paths().unwrap().iter().all(|row| row.3.is_none()));
            guard.register_import(&display, &content_hash(&display).unwrap(), 7, Some(&raw)).unwrap();
            let paths = guard.all_paths().unwrap();
            assert_eq!(paths.iter().find(|row| row.0 == display).unwrap().3.as_ref(), Some(&raw));
        }
    }

    #[test]
    fn late_jpeg_does_not_hide_or_claim_a_standalone_raw() {
        let dir = tempfile::tempdir().unwrap();
        let library = dir.path().join("library");
        std::fs::create_dir(&library).unwrap();
        let raw = library.join("a.raf");
        let display = library.join("a.jpg");
        std::fs::write(&raw, b"negative").unwrap();
        let db = Database::open(&dir.path().join("library.db")).unwrap();
        let db = Arc::new(Mutex::new(db));
        let scanner = LibraryScanner::new(db.clone(), library, None);
        scanner.run_scan();
        let id = crate::lock_db(&db).image_id_for_path(&raw).unwrap().unwrap();

        std::fs::write(&display, b"display").unwrap();
        scanner.run_scan();
        scanner.run_scan();
        let db = crate::lock_db(&db);
        assert_eq!(db.image_id_for_path(&raw).unwrap(), Some(id));
        let rows = db.all_paths().unwrap();
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().all(|(_, status, _, companion)| {
            *status == ImageStatus::Present && companion.is_none()
        }));

        // A verified import can still reconcile the two rows.
        let display_id = db.image_id_for_path(&display).unwrap().unwrap();
        let merged = db
            .reconcile_imported_raw(
                &display,
                &content_hash(&display).unwrap(),
                7,
                &raw,
                &content_hash(&raw).unwrap(),
            )
            .unwrap();
        assert_eq!(merged, display_id);
        let rows = db.all_paths().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].3.as_ref(), Some(&raw));
    }

    /// A companion this library already claims is never adopted as a photo of
    /// its own — even when it is nowhere near its display file.
    ///
    /// `place_pair` makes that separation impossible for a *newly* transferred
    /// photo, but a library that already diverged (or a user who moved a file
    /// by hand) still has orphans on disk, and the scanner regroups from disk
    /// by directory and stem: a lone RAF is its own `ImageGroup`. Building the
    /// known set from `path` alone left the second row nothing to collide
    /// with, so the scanner minted it, `insert_image_with_raw` stamped it, and
    /// sync replicated the ghost to every peer.
    #[test]
    fn an_orphaned_companion_is_not_adopted_as_a_second_photo() {
        let dir = tempfile::tempdir().expect("tempdir");
        let library = dir.path().join("library");
        std::fs::create_dir_all(library.join("2019/07")).expect("month");
        std::fs::create_dir_all(library.join("2026/08")).expect("other month");

        // The shape a diverged transfer leaves behind: one row, two files,
        // two directories.
        let display = library.join("2019/07/DSCF0001.JPG");
        let raw = library.join("2026/08/DSCF0001.RAF");
        std::fs::write(&display, b"\xff\xd8\xffthe display file").expect("write");
        std::fs::write(&raw, b"the negative").expect("write");

        let db = Database::open(&dir.path().join("library.db")).expect("open");
        let hash = content_hash(&display).expect("hash");
        db.insert_image_with_raw(&display, &hash, 4, Some(&raw))
            .expect("insert");
        let db = Arc::new(Mutex::new(db));

        LibraryScanner::new(db.clone(), library.clone(), None).run_scan();
        LibraryScanner::new(db.clone(), library, None).run_scan();

        assert_eq!(
            db.lock().unwrap().count().unwrap(),
            1,
            "the companion is already spoken for; it is not a new photograph"
        );
    }

    /// A device staging folder that ends up inside the library — the macOS
    /// default, where `library_dir` *is* `config_dir()` — is not a source of
    /// photographs. Its originals are downloads the import deletes again;
    /// adopting them replicated a phantom per download to the peer.
    #[test]
    fn nothing_under_an_excluded_root_is_adopted() {
        let (dir, db, _) = library_with_a_remote_row();
        let library = dir.path().join("library");
        // Visible on purpose: the hidden-dir rule would skip `.devices` on its
        // own, and this is about the absolute-path exclusion.
        let staging = library.join("devices/phone-1");
        std::fs::create_dir_all(staging.join("DCIM/100APPLE")).expect("staging");
        std::fs::write(staging.join("DCIM/100APPLE/IMG_0001.JPG"), b"\xff\xd8\xffstaged")
            .expect("write");
        let before = db.lock().unwrap().count().unwrap();

        let (scanner, calls) = counting(db.clone(), library.clone());
        let scanner = scanner.exclude_root(library.join("devices"));
        scanner.run_scan();
        scanner.run_scan();

        assert_eq!(db.lock().unwrap().count().unwrap(), before, "the staged copy is not a photo");
        assert_eq!(calls.load(Ordering::SeqCst), 0, "and nothing changed");

        // The same tree without the exclusion *is* adopted — so the test is
        // measuring the exclusion and not some other reason to skip the file.
        LibraryScanner::new(db.clone(), library, None).run_scan();
        assert_eq!(db.lock().unwrap().count().unwrap(), before + 1);
    }

    /// The real staging folder is dot-prefixed, which the scanner skips with
    /// no help at all.
    #[test]
    fn a_hidden_staging_folder_is_skipped_without_being_told() {
        let (dir, db, _) = library_with_a_remote_row();
        let library = dir.path().join("library");
        let staging = library.join(".devices/phone-1/DCIM/100APPLE");
        std::fs::create_dir_all(&staging).expect("staging");
        std::fs::write(staging.join("IMG_0001.JPG"), b"\xff\xd8\xffstaged").expect("write");
        let before = db.lock().unwrap().count().unwrap();

        LibraryScanner::new(db.clone(), library, None).run_scan();
        assert_eq!(db.lock().unwrap().count().unwrap(), before);
    }

    /// A scanner whose change hook counts its calls.
    fn counting(
        db: Arc<Mutex<Database>>,
        library: PathBuf,
    ) -> (LibraryScanner, Arc<std::sync::atomic::AtomicUsize>) {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hook = {
            let calls = calls.clone();
            Arc::new(move || {
                calls.fetch_add(1, Ordering::SeqCst);
            })
        };
        (LibraryScanner::new(db, library, None).on_change(hook), calls)
    }

    #[test]
    fn a_scan_that_found_nothing_new_says_nothing() {
        // This runs every 60 seconds for the life of the process. A hook that
        // fired unconditionally would have the grid re-read the library once
        // a minute forever, for a library that had not moved.
        let (dir, db, _) = library_with_a_remote_row();
        let (scanner, calls) = counting(db, dir.path().join("library"));

        scanner.run_scan();
        assert_eq!(calls.load(Ordering::SeqCst), 0, "nothing changed");
    }

    #[test]
    fn a_scan_that_inserted_a_photo_says_so() {
        // The gap this exists for: drop photos into `library_dir` with the
        // window open, and until now the grid kept showing what it read at
        // startup.
        let (dir, db, _) = library_with_a_remote_row();
        let library = dir.path().join("library");
        let (scanner, calls) = counting(db, library.clone());

        std::fs::write(library.join("new.jpg"), b"\xff\xd8\xffnew").expect("write");
        scanner.run_scan();
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // ...and once it has settled, it goes quiet again.
        scanner.run_scan();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_photo_that_vanished_or_came_back_says_so() {
        let (dir, db, _) = library_with_a_remote_row();
        let library = dir.path().join("library");
        let (scanner, calls) = counting(db, library.clone());

        let photo = library.join("mine.jpg");
        let bytes = std::fs::read(&photo).expect("read");
        std::fs::remove_file(&photo).expect("delete");
        scanner.run_scan();
        assert_eq!(calls.load(Ordering::SeqCst), 1, "marked missing");

        std::fs::write(&photo, &bytes).expect("restore");
        scanner.run_scan();
        assert_eq!(calls.load(Ordering::SeqCst), 2, "marked present again");

        scanner.run_scan();
        assert_eq!(calls.load(Ordering::SeqCst), 2, "and then quiet");
    }

    fn img(path: &str) -> ImageFile {
        ImageFile { path: PathBuf::from(path), size: 42 }
    }

    #[test]
    fn map_entry_no_companions() {
        let g = ImageGroup {
            display: img("/lib/DSCF0001.JPG"),
            companions: vec![],
        };
        let (path, (size, raw)) = group_map_entry(g);
        assert_eq!(path, PathBuf::from("/lib/DSCF0001.JPG"));
        assert_eq!(size, 42);
        assert!(raw.is_none());
    }

    #[test]
    fn map_entry_one_companion_stored() {
        let g = ImageGroup {
            display: img("/lib/DSCF0001.JPG"),
            companions: vec![img("/lib/DSCF0001.RAF")],
        };
        let (_, (_, raw)) = group_map_entry(g);
        assert_eq!(raw, Some(PathBuf::from("/lib/DSCF0001.RAF")));
    }

    #[test]
    fn map_entry_multiple_companions_keeps_first() {
        // Current schema supports only one companion per image.  The first
        // companion is kept; extras are dropped with a warning.  This test
        // pins the current behavior so any future multi-companion schema
        // change is deliberate.
        let g = ImageGroup {
            display: img("/lib/DSCF0001.JPG"),
            companions: vec![img("/lib/DSCF0001.RAF"), img("/lib/DSCF0001.XMP")],
        };
        let (_, (_, raw)) = group_map_entry(g);
        assert_eq!(raw, Some(PathBuf::from("/lib/DSCF0001.RAF")));
    }
}
