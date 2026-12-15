//! Library restructure — plan and execute moving already-imported files to
//! match a (possibly changed) destination-path template.

use std::path::Path;
use std::sync::{Arc, Mutex};

use maple_db::lock_db;
use maple_import::PlannedMove;

/// Compute the restructure plan for every present library image against
/// `folder_template`/`filename_template`. An empty result means every file
/// already sits where the template would put it.
pub fn plan(
    db: &Arc<Mutex<maple_db::Database>>,
    library_dir: &Path,
    folder_template: &str,
    filename_template: &str,
) -> anyhow::Result<Vec<PlannedMove>> {
    // Drop the database mutex before resolving templates and mtime fallbacks.
    let candidates = lock_db(db).restructure_candidates()?;
    Ok(maple_import::plan_moves(
        &candidates,
        library_dir,
        folder_template,
        filename_template,
    ))
}

/// Wait for active reconciliation, then keep the paths exclusive through
/// both the filesystem moves and the corresponding database updates.
pub fn execute(
    db: &Arc<Mutex<maple_db::Database>>,
    planned: &[PlannedMove],
    on_progress: impl FnMut(usize, usize),
) -> maple_db::MoveReport {
    maple_db::restructure_library(db, planned, on_progress)
}

#[cfg(test)]
mod tests {
    use super::*;
    use maple_db::{Database, ImageStatus, LibraryScanner};
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn scan_waits_for_the_new_location_while_another_library_keeps_working() {
        let dir = tempfile::tempdir().unwrap();
        let library = dir.path().join("photos");
        std::fs::create_dir(&library).unwrap();
        let display = library.join("photo.jpg");
        let raw = library.join("photo.raf");
        std::fs::write(&display, b"display").unwrap();
        std::fs::write(&raw, b"raw").unwrap();
        let db = Database::open(&dir.path().join("photos.db")).unwrap();
        db.insert_image_with_raw(&display, &[1; 32], 7, Some(&raw))
            .unwrap();
        let id = db.image_id_for_path(&display).unwrap().unwrap();
        let db = Arc::new(Mutex::new(db));
        let planned = plan(&db, &library, "moved", "{original}").unwrap();
        assert_eq!(planned.len(), 1);
        let new_display = planned[0].new_path.clone();
        let new_raw = planned[0].new_raw_path.clone().unwrap();

        let other = dir.path().join("other");
        std::fs::create_dir(&other).unwrap();
        let other_db = Database::open(&dir.path().join("other.db")).unwrap();
        let missing = other.join("absent.jpg");
        other_db.insert_image(&missing, &[2; 32], 1).unwrap();
        let other_db = Arc::new(Mutex::new(other_db));

        // Progress runs after the rename, before execute updates SQLite.
        let timeout = Duration::from_secs(5);
        let (moved, gap) = mpsc::channel();
        let (resume, paused) = mpsc::channel();
        let worker_db = db.clone();
        let worker = std::thread::spawn(move || {
            execute(&worker_db, &planned, |_, _| {
                moved.send(()).unwrap();
                paused.recv_timeout(timeout).unwrap();
            })
        });
        gap.recv_timeout(timeout).unwrap();
        assert!(new_display.exists() && new_raw.exists());
        assert_eq!(
            db.try_lock().unwrap().image_id_for_path(&display).unwrap(),
            Some(id)
        );

        let (starting, started) = mpsc::channel();
        let (finished, done) = mpsc::channel();
        let scanner = LibraryScanner::new(db.clone(), library, None);
        let scan = std::thread::spawn(move || {
            starting.send(()).unwrap();
            scanner.run_scan();
            finished.send(()).unwrap();
        });
        started.recv_timeout(timeout).unwrap();
        LibraryScanner::new(other_db.clone(), other, None).run_scan();
        assert_eq!(
            lock_db(&other_db).all_paths().unwrap()[0].1,
            ImageStatus::Missing
        );
        assert_eq!(
            done.recv_timeout(Duration::from_millis(100)),
            Err(mpsc::RecvTimeoutError::Timeout),
        );
        resume.send(()).unwrap();
        done.recv_timeout(timeout).unwrap();
        assert_eq!(worker.join().unwrap().moved, 1);
        scan.join().unwrap();

        let guard = lock_db(&db);
        assert_eq!(guard.image_id_for_path(&new_display).unwrap(), Some(id));
        let rows = guard.all_paths().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].1, ImageStatus::Present);
        assert_eq!(rows[0].3.as_ref(), Some(&new_raw));
    }
}
