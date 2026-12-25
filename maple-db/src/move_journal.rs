//! A move crosses two stores. Commit the intent before touching disk, then
//! update the original image and retire the intent in one SQLite transaction.
//! Recovery only observes the filesystem. It never removes or replaces files.

use crate::{Database, lock_db, path_from_db, path_to_db, with_library_paths};
use anyhow::{Result, ensure};
use maple_import::PlannedMove;
use rusqlite::params;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(Default)]
pub struct MoveReport {
    pub moved: usize,
    pub file_errors: usize,
    pub database_errors: usize,
}

/// Keep the database mutex free during filesystem work and progress callbacks.
pub fn restructure_library(
    db: &Mutex<Database>,
    planned: &[PlannedMove],
    mut progress: impl FnMut(usize, usize),
) -> MoveReport {
    with_library_paths(db, || {
        let mut report = MoveReport::default();
        for (index, mv) in planned.iter().enumerate() {
            if let Err(err) = preflight(mv) {
                tracing::warn!("Cannot move {}: {err:#}", mv.current_path.display());
                report.file_errors += 1;
                progress(index + 1, planned.len());
                continue;
            }

            let started = lock_db(db).record_move(mv);
            if let Err(err) = started {
                tracing::warn!("Cannot journal move {}: {err:#}", mv.id);
                report.database_errors += 1;
                progress(index + 1, planned.len());
                continue;
            }

            let outcome = maple_import::execute_moves(std::slice::from_ref(mv), |_, _| {});
            progress(index + 1, planned.len());
            // Even a failed move can have changed one half of a pair.
            let (display, raw) = match observed_paths(mv) {
                Ok(paths) => paths,
                Err(err) => {
                    tracing::warn!("Move {} requires recovery: {err:#}", mv.id);
                    report.file_errors += 1;
                    continue;
                }
            };
            let complete = outcome.moved == 1 && display == mv.new_path && raw == mv.new_raw_path;
            if let Err(err) = lock_db(db).finish_move(mv, &display, raw.as_deref()) {
                tracing::warn!("Cannot commit move {}: {err:#}", mv.id);
                report.database_errors += 1;
            } else if complete {
                report.moved += 1;
            } else {
                report.file_errors += 1;
            }
        }
        report
    })
}

fn preflight(mv: &PlannedMove) -> Result<()> {
    ensure!(
        mv.current_raw_path.is_some() == mv.new_raw_path.is_some(),
        "incomplete RAW plan"
    );
    for (old, new) in std::iter::once((&mv.current_path, &mv.new_path))
        .chain(mv.current_raw_path.iter().zip(&mv.new_raw_path))
    {
        ensure!(
            old.symlink_metadata()?.is_file(),
            "not a regular file: {}",
            old.display()
        );
        if old != new {
            ensure!(
                matches!(new.symlink_metadata(), Err(e) if e.kind() == std::io::ErrorKind::NotFound),
                "destination unavailable: {}",
                new.display()
            );
        }
    }
    Ok(())
}

fn observed_paths(mv: &PlannedMove) -> Result<(PathBuf, Option<PathBuf>)> {
    fn locate(old: &Path, new: &Path) -> Result<PathBuf> {
        let found = match (old.try_exists()?, new.try_exists()?) {
            (true, false) => old,
            (false, true) => new,
            (true, true) if old == new => old,
            _ => anyhow::bail!("cannot distinguish {} and {}", old.display(), new.display()),
        };
        ensure!(
            found.symlink_metadata()?.is_file(),
            "unexpected file type at {}",
            found.display()
        );
        Ok(found.to_owned())
    }
    let display = locate(&mv.current_path, &mv.new_path)?;
    let raw = mv
        .current_raw_path
        .as_ref()
        .zip(mv.new_raw_path.as_ref())
        .map(|(old, new)| locate(old, new))
        .transpose()?;
    Ok((display, raw))
}

impl Database {
    // Older scans could assign the same RAW to two images. Never move it
    // away from the other owner. A pending move also reserves both ends,
    // even when a file is temporarily absent from both locations.
    fn check_move_ownership(&self, mv: &PlannedMove) -> Result<()> {
        let conflict: bool = self.conn.query_row(
            "SELECT EXISTS (
                SELECT 1 FROM images WHERE id != ?1 AND
                  (path IN (?2, ?3, ?4, ?5) OR raw_path IN (?2, ?3, ?4, ?5))
                UNION ALL
                SELECT 1 FROM pending_moves WHERE image_id != ?1 AND
                  (old_path IN (?2, ?3, ?4, ?5) OR old_raw IN (?2, ?3, ?4, ?5)
                   OR new_path IN (?2, ?3, ?4, ?5) OR new_raw IN (?2, ?3, ?4, ?5))
            )",
            params![
                mv.id,
                path_to_db(&mv.current_path),
                mv.current_raw_path.as_deref().map(path_to_db),
                path_to_db(&mv.new_path),
                mv.new_raw_path.as_deref().map(path_to_db),
            ],
            |r| r.get(0),
        )?;
        ensure!(!conflict, "another image or pending move claims this path");
        Ok(())
    }

    fn record_move(&self, mv: &PlannedMove) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        self.check_move_ownership(mv)?;
        // A plan may have gone stale while the confirmation dialog was open.
        let n = tx.execute(
            "INSERT INTO pending_moves(image_id, old_path, old_raw, new_path, new_raw)
             SELECT id, path, raw_path, ?4, ?5 FROM images
             WHERE id = ?1 AND path = ?2 AND raw_path IS ?3 AND locality = 'local'",
            params![
                mv.id,
                path_to_db(&mv.current_path),
                mv.current_raw_path.as_deref().map(path_to_db),
                path_to_db(&mv.new_path),
                mv.new_raw_path.as_deref().map(path_to_db)
            ],
        )?;
        ensure!(n == 1, "stale move");
        tx.commit()?;
        Ok(())
    }

    fn finish_move(&self, mv: &PlannedMove, display: &Path, raw: Option<&Path>) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        self.check_move_ownership(mv)?;
        let n = tx.execute(
            "UPDATE images SET path = ?1, raw_path = ?2, filename = ?3
             WHERE id = ?4 AND path = ?5 AND raw_path IS ?6 AND locality = 'local'",
            params![
                path_to_db(display),
                raw.map(path_to_db),
                display.file_name().unwrap_or_default().to_string_lossy(),
                mv.id,
                path_to_db(&mv.current_path),
                mv.current_raw_path.as_deref().map(path_to_db)
            ],
        )?;
        ensure!(n == 1, "image changed during move");
        // A partial import can be reorganized before its companion is retried.
        // Its receipt must follow the actual file, including during recovery.
        for (old, actual) in std::iter::once((mv.current_path.as_path(), display))
            .chain(mv.current_raw_path.as_deref().zip(raw))
        {
            if old != actual {
                tx.execute(
                    "UPDATE import_receipts SET destination = ?1 WHERE destination = ?2",
                    params![path_to_db(actual), path_to_db(old)],
                )?;
            }
        }
        ensure!(
            tx.execute("DELETE FROM pending_moves WHERE image_id = ?1", [mv.id])? == 1,
            "move intent disappeared"
        );
        tx.commit()?;
        Ok(())
    }

    fn pending_moves(&self) -> Result<Vec<PlannedMove>> {
        let mut stmt = self
            .conn
            .prepare("SELECT image_id, old_path, old_raw, new_path, new_raw FROM pending_moves")?;
        let rows = stmt.query_map([], |r| {
            let new_path = path_from_db(r.get(3)?);
            Ok(PlannedMove {
                id: r.get(0)?,
                current_path: path_from_db(r.get(1)?),
                current_raw_path: r.get::<_, Option<String>>(2)?.map(path_from_db),
                new_filename: new_path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                new_path,
                new_raw_path: r.get::<_, Option<String>>(4)?.map(path_from_db),
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub(super) fn pending_move_paths(&self) -> Result<HashSet<PathBuf>> {
        let mut paths = HashSet::new();
        for mv in self.pending_moves()? {
            paths.extend([mv.current_path, mv.new_path]);
            paths.extend(mv.current_raw_path);
            paths.extend(mv.new_raw_path);
        }
        Ok(paths)
    }

    pub(super) fn recover_moves(&self) -> Result<()> {
        for mv in self.pending_moves()? {
            let recovered = observed_paths(&mv)
                .and_then(|(display, raw)| self.finish_move(&mv, &display, raw.as_deref()));
            if let Err(err) = recovered {
                tracing::warn!("Move {} still pending: {err:#}", mv.id);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LibraryScanner;
    use std::{fs, sync::Arc};

    fn pair() -> (tempfile::TempDir, Database, PlannedMove) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&dir.path().join("library.db")).unwrap();
        let root = dir.path().join("photos");
        fs::create_dir(&root).unwrap();
        let jpg = root.join("a.jpg");
        let raw = root.join("a.raf");
        fs::write(&jpg, b"photo").unwrap();
        fs::write(&raw, b"raw").unwrap();
        db.insert_image_with_raw(&jpg, &[7; 32], 5, Some(&raw))
            .unwrap();
        let candidates = db.restructure_candidates().unwrap();
        let plan = maple_import::plan_moves(&candidates, &root, "new", "b").remove(0);
        (dir, db, plan)
    }

    #[test]
    fn shared_raw_blocks_restructure_before_either_file_moves() {
        let (_dir, db, mv) = pair();
        let raw = mv.current_raw_path.as_ref().unwrap();
        db.insert_image(raw, &[8; 32], 3).unwrap();
        let db = Mutex::new(db);
        let report = restructure_library(&db, std::slice::from_ref(&mv), |_, _| {});
        assert_eq!((report.moved, report.database_errors), (0, 1));
        assert!(lock_db(&db).pending_moves().unwrap().is_empty());
        assert_eq!(fs::read(&mv.current_path).unwrap(), b"photo");
        assert_eq!(fs::read(raw).unwrap(), b"raw");
        assert!(!mv.new_path.exists());
    }

    #[test]
    fn pending_move_reserves_an_absent_raw_destination() {
        let (dir, db, mv) = pair();
        db.record_move(&mv).unwrap();
        fs::remove_file(mv.current_raw_path.as_ref().unwrap()).unwrap();
        let other = dir.path().join("photos/other.raf");
        fs::write(&other, b"other").unwrap();
        db.insert_image(&other, &[8; 32], 5).unwrap();
        let plan = PlannedMove {
            id: db.image_id_for_path(&other).unwrap().unwrap(),
            current_path: other.clone(),
            current_raw_path: None,
            new_path: mv.new_raw_path.clone().unwrap(),
            new_raw_path: None,
            new_filename: "b.raf".into(),
        };
        let db = Mutex::new(db);
        let report = restructure_library(&db, &[plan], |_, _| {});
        assert_eq!((report.moved, report.database_errors), (0, 1));
        assert_eq!(fs::read(other).unwrap(), b"other");
        drop(db);

        let db = Database::open(&dir.path().join("library.db")).unwrap();
        assert_eq!(db.pending_moves().unwrap(), vec![mv]);
    }

    #[test]
    fn recovery_leaves_a_newly_claimed_raw_pending() {
        let (dir, db, mv) = pair();
        db.record_move(&mv).unwrap();
        let raw = mv.new_raw_path.as_ref().unwrap();
        fs::create_dir(raw.parent().unwrap()).unwrap();
        fs::rename(mv.current_raw_path.as_ref().unwrap(), raw).unwrap();
        db.insert_image(raw, &[8; 32], 3).unwrap();
        drop(db);

        let db = Database::open(&dir.path().join("library.db")).unwrap();
        assert_eq!(db.image_by_id(mv.id).unwrap().unwrap().raw_path, mv.current_raw_path);
        assert_eq!(db.pending_moves().unwrap(), vec![mv]);
    }

    #[test]
    fn rejected_path_update_is_recovered_on_open_without_scanner_duplicates() {
        let (dir, db, mv) = pair();
        db.conn
            .execute_batch(
                "CREATE TEMP TRIGGER reject_path BEFORE UPDATE OF path ON images
             BEGIN SELECT RAISE(ABORT, 'write failed'); END;",
            )
            .unwrap();
        let db = Arc::new(Mutex::new(db));
        let report = restructure_library(&db, std::slice::from_ref(&mv), |_, _| {});
        assert_eq!(
            (report.moved, report.file_errors, report.database_errors),
            (0, 0, 1)
        );
        assert!(mv.new_path.exists() && mv.new_raw_path.as_ref().unwrap().exists());
        LibraryScanner::new(db.clone(), dir.path().join("photos"), None).run_scan();
        let rows = lock_db(&db).all_paths().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].1, crate::ImageStatus::Present);
        assert_eq!(rows[0].0, mv.current_path);
        drop(db);

        let db = Database::open(&dir.path().join("library.db")).unwrap();
        assert_eq!(db.image_id_for_path(&mv.new_path).unwrap(), Some(mv.id));
        assert_eq!(db.all_paths().unwrap()[0].3, mv.new_raw_path);
        assert!(db.pending_moves().unwrap().is_empty());
    }

    #[test]
    fn restart_between_pair_members_keeps_both_actual_locations() {
        let (dir, db, mv) = pair();
        db.record_move(&mv).unwrap();
        fs::create_dir(mv.new_path.parent().unwrap()).unwrap();
        fs::rename(&mv.current_path, &mv.new_path).unwrap();
        drop(db);

        let db = Database::open(&dir.path().join("library.db")).unwrap();
        assert_eq!(db.image_id_for_path(&mv.new_path).unwrap(), Some(mv.id));
        assert_eq!(db.all_paths().unwrap()[0].3, mv.current_raw_path);
        assert!(db.pending_moves().unwrap().is_empty());
        // A subsequent restructure can finish the RAW even though the
        // display already matches the template.
        let root = dir.path().join("photos");
        let remaining =
            maple_import::plan_moves(&db.restructure_candidates().unwrap(), &root, "new", "b");
        let db = Mutex::new(db);
        assert_eq!(restructure_library(&db, &remaining, |_, _| {}).moved, 1);
        assert_eq!(lock_db(&db).all_paths().unwrap()[0].3, mv.new_raw_path);
    }

    #[test]
    fn pending_import_follows_a_recovered_move() {
        let (dir, db, mv) = pair();
        let root = dir.path().join("photos");
        let source = dir.path().join("card.jpg");
        fs::copy(&mv.current_path, &source).unwrap();
        db.record_import_copy(&root, "", "{original}", &source, &mv.current_path).unwrap();
        db.record_move(&mv).unwrap();
        fs::create_dir(mv.new_path.parent().unwrap()).unwrap();
        fs::rename(&mv.current_path, &mv.new_path).unwrap();
        drop(db);

        let db = Database::open(&dir.path().join("library.db")).unwrap();
        let previous = db.pending_imports(&root, "", "{original}").unwrap();
        let summary = maple_import::copy_images_resuming(
            std::slice::from_ref(&source), &root, "", "{original}", &previous, |_, _| {},
        ).unwrap();
        assert_eq!((summary.reused, summary.copied, summary.failed), (1, 0, 0));
        assert_eq!(summary.destination_map()[&source], mv.new_path);
    }

    #[test]
    fn ambiguous_destinations_remain_pending_and_untouched() {
        let (dir, db, mv) = pair();
        db.record_move(&mv).unwrap();
        fs::create_dir(mv.new_path.parent().unwrap()).unwrap();
        fs::write(&mv.new_path, b"another file").unwrap();
        drop(db);

        let db = Database::open(&dir.path().join("library.db")).unwrap();
        assert_eq!(db.pending_moves().unwrap().len(), 1);
        assert_eq!(fs::read(&mv.current_path).unwrap(), b"photo");
        assert_eq!(fs::read(&mv.new_path).unwrap(), b"another file");
    }
}
