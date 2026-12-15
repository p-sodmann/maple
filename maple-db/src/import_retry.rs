//! Local import receipts. Keep each destination until the entire group has
//! been registered. A retry must verify both files before reusing a receipt.

use crate::{Database, path_from_db, path_to_db};
use rusqlite::{Connection, params};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

pub(crate) fn ensure_schema(conn: &Connection) -> anyhow::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS import_receipts (
            root TEXT NOT NULL,
            folder_template TEXT NOT NULL,
            filename_template TEXT NOT NULL,
            source TEXT NOT NULL,
            destination TEXT NOT NULL,
            PRIMARY KEY (root, folder_template, filename_template, source)
        ) WITHOUT ROWID;",
    )?;
    Ok(())
}

impl Database {
    /// Destinations whose grouping is still owned by an incomplete import.
    pub(super) fn pending_copy_paths(&self) -> anyhow::Result<HashSet<PathBuf>> {
        let mut stmt = self.conn.prepare("SELECT destination FROM import_receipts")?;
        let rows = stmt.query_map([], |r| Ok(path_from_db(r.get(0)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn pending_imports(
        &self,
        root: &Path,
        folder: &str,
        filename: &str,
    ) -> anyhow::Result<HashMap<PathBuf, PathBuf>> {
        let mut stmt = self.conn.prepare(
            "SELECT source, destination FROM import_receipts
             WHERE root = ?1 AND folder_template = ?2 AND filename_template = ?3",
        )?;
        let rows = stmt.query_map(params![path_to_db(root), folder, filename], |row| {
            Ok((path_from_db(row.get(0)?), path_from_db(row.get(1)?)))
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn record_import_copy(
        &self,
        root: &Path,
        folder: &str,
        filename: &str,
        source: &Path,
        destination: &Path,
    ) -> anyhow::Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO import_receipts
             (root, folder_template, filename_template, source, destination)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                path_to_db(root),
                folder,
                filename,
                path_to_db(source),
                path_to_db(destination)
            ],
        )?;
        Ok(())
    }

    pub fn complete_imports(
        &self,
        root: &Path,
        folder: &str,
        filename: &str,
        sources: &[&Path],
    ) -> anyhow::Result<()> {
        if sources.is_empty() {
            return Ok(());
        }
        let root = path_to_db(root);
        let tx = self.conn.unchecked_transaction()?;
        {
            let mut stmt = tx.prepare(
                "DELETE FROM import_receipts WHERE root = ?1 AND folder_template = ?2
                 AND filename_template = ?3 AND source = ?4",
            )?;
            for source in sources {
                stmt.execute(params![root, folder, filename, path_to_db(source)])?;
            }
        }
        tx.commit()?;
        Ok(())
    }
}

impl Database {
    /// A failed display copy can leave its RAW in the library long enough
    /// for the scanner to index it as a standalone photo. Only fold a
    /// verified, unannotated local row into this import. A linked photo
    /// stays intact and the caller retains both receipts for manual retry.
    pub fn reconcile_imported_raw(
        &self,
        display: &Path,
        display_hash: &[u8; 32],
        size: u64,
        raw: &Path,
        raw_hash: &[u8; 32],
    ) -> anyhow::Result<i64> {
        let Some(raw_id) = self.image_id_for_path(raw)? else {
            return self.register_import(display, display_hash, size, Some(raw));
        };
        self.check_standalone_raw(raw_id, raw, raw_hash, display)?;

        // Register first so a conflict can never destroy the standalone row.
        // On interruption the outstanding receipts replay this same step.
        let id = self.register_import(display, display_hash, size, None)?;
        anyhow::ensure!(id != raw_id, "display and RAW must be different files");
        let (rev, device) = self.stamp()?;
        let deletion = self.stamp()?;
        let tx = self.conn.unchecked_transaction()?;
        // The preflight avoids registering a display on an unsafe retry.
        // Recheck inside the transaction since another connection may have
        // edited the RAW while the display was being registered.
        self.check_standalone_raw(raw_id, raw, raw_hash, display)?;
        let changed = tx.execute(
            "UPDATE images SET raw_path = ?1, rev = ?2, rev_dev = ?3
             WHERE id = ?4 AND (raw_path IS NULL OR raw_path = ?1)",
            params![path_to_db(raw), rev, device, id],
        )?;
        anyhow::ensure!(
            changed == 1,
            "display already has a different RAW companion"
        );
        Self::tombstone(&tx, "images", &[raw_id], deletion)?;
        tx.execute("DELETE FROM images WHERE id = ?1", [raw_id])?;
        tx.commit()?;
        Ok(id)
    }

    fn check_standalone_raw(
        &self,
        raw_id: i64,
        raw: &Path,
        raw_hash: &[u8; 32],
        display: &Path,
    ) -> anyhow::Result<()> {
        let safe: bool = self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM images
             WHERE id = ?1 AND locality = 'local' AND hash = ?2 AND path = ?3 AND raw_path IS NULL
               AND stack_id IS NULL
               AND NOT EXISTS (SELECT 1 FROM stacks WHERE cover_image_id = ?1)
               AND NOT EXISTS (SELECT 1 FROM collection_images WHERE image_id = ?1)
               AND NOT EXISTS (SELECT 1 FROM face_detections WHERE image_id = ?1
                               AND (person_id IS NOT NULL OR skipped != 0))
               AND NOT EXISTS (SELECT 1 FROM pending_moves WHERE image_id = ?1
                               OR ?3 IN (old_path, old_raw, new_path, new_raw))
               AND NOT EXISTS (SELECT 1 FROM images WHERE raw_path = ?3 AND path <> ?4))",
            params![
                raw_id,
                raw_hash.as_slice(),
                path_to_db(raw),
                path_to_db(display)
            ],
            |row| row.get(0),
        )?;
        anyhow::ensure!(
            safe,
            "RAW already belongs to a different or annotated library row"
        );

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync::Entity;

    #[test]
    fn a_late_companion_updates_the_peer_once() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&dir.path().join("library.db")).unwrap();
        let peer = Database::open(&dir.path().join("peer.db")).unwrap();
        let display = dir.path().join("a.jpg");
        let raw = dir.path().join("a.raf");
        let id = db.register_import(&display, &[5; 32], 50, None).unwrap();
        let first = db.collect_changes(0, 100).unwrap();
        peer.apply_batch(&first).unwrap();
        let peer_id = peer.image_id_for_path(&display).unwrap().unwrap();
        assert!(
            peer.image_by_id(peer_id)
                .unwrap()
                .unwrap()
                .raw_path
                .is_none()
        );

        let retry = || db.register_import(&display, &[5; 32], 50, Some(&raw));
        assert_eq!(retry().unwrap(), id);
        let second = db.collect_changes(first.next_rev, 100).unwrap();
        peer.apply_batch(&second).unwrap();
        assert_eq!(
            peer.image_by_id(peer_id)
                .unwrap()
                .unwrap()
                .raw_path
                .as_ref(),
            Some(&raw)
        );
        assert_eq!(retry().unwrap(), id);
        assert!(db.collect_changes(second.next_rev, 100).unwrap().is_empty());
    }

    #[test]
    fn retry_cannot_claim_another_displays_companion() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&dir.path().join("library.db")).unwrap();
        let display = dir.path().join("a.jpg");
        let raw = dir.path().join("a.raf");
        db.register_import(&display, &[5; 32], 50, Some(&raw))
            .unwrap();
        let other = dir.path().join("b.jpg");
        assert!(
            db.register_import(&other, &[6; 32], 60, Some(&raw))
                .is_err()
        );
        assert!(db.register_import(&raw, &[4; 32], 100, None).is_err());
        assert_eq!(db.all_paths().unwrap().len(), 1);
    }

    #[test]
    fn retry_preserves_a_cover_even_after_stack_membership_changes() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&dir.path().join("library.db")).unwrap();
        let display = dir.path().join("a.jpg");
        let raw = dir.path().join("a.raf");
        let id = db.register_import(&raw, &[4; 32], 100, None).unwrap();
        let stack = db.create_stack().unwrap();
        db.set_image_stack(id, Some(stack)).unwrap();
        db.set_stack_cover(stack, id).unwrap();
        db.set_image_stack(id, None).unwrap();

        assert!(
            db.reconcile_imported_raw(&display, &[5; 32], 50, &raw, &[4; 32])
                .is_err()
        );
        assert_eq!(db.image_id_for_path(&raw).unwrap(), Some(id));
        assert!(db.image_id_for_path(&display).unwrap().is_none());
    }

    #[test]
    fn folding_a_raw_replicates_generated_child_deletions_only_after_commit() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&dir.path().join("library.db")).unwrap();
        let peer = Database::open(&dir.path().join("peer.db")).unwrap();
        let display = dir.path().join("a.jpg");
        let raw = dir.path().join("a.raf");
        let id = db.register_import(&raw, &[4; 32], 100, None).unwrap();
        db.insert_ai_description(id, "model", "mountains").unwrap();
        db.insert_face_detection(id, [0.0, 0.0, 1.0, 1.0], &[1.0], 0.9)
            .unwrap();
        db.insert_image(&display, &[5; 32], 50).unwrap();
        let first = db.collect_changes(0, 100).unwrap();
        peer.apply_batch(&first).unwrap();

        db.conn
            .execute_batch(
                "CREATE TEMP TRIGGER reject_raw_delete BEFORE DELETE ON images
             BEGIN SELECT RAISE(ABORT, 'delete failed'); END;",
            )
            .unwrap();
        let retry = || db.reconcile_imported_raw(&display, &[5; 32], 50, &raw, &[4; 32]);
        assert!(retry().is_err());
        assert!(db.collect_changes(first.next_rev, 100).unwrap().is_empty());
        assert_eq!(db.faces_for_image(id).unwrap().len(), 1);
        assert_eq!(db.ai_descriptions_for_image(id).unwrap().len(), 1);
        db.conn
            .execute_batch("DROP TRIGGER reject_raw_delete")
            .unwrap();

        retry().unwrap();
        let second = db.collect_changes(first.next_rev, 100).unwrap();
        for entity in [Entity::Image, Entity::AiDescription, Entity::FaceDetection] {
            assert!(second.tombstones.iter().any(|t| t.entity == entity));
        }
        peer.apply_batch(&second).unwrap();
        assert!(peer.image_id_for_path(&raw).unwrap().is_none());
        let peer_id = peer.image_id_for_path(&display).unwrap().unwrap();
        assert_eq!(
            peer.image_by_id(peer_id).unwrap().unwrap().raw_path,
            Some(raw)
        );
    }

    #[test]
    fn retry_keeps_user_decisions_on_a_standalone_raw() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&dir.path().join("library.db")).unwrap();
        let display = dir.path().join("a.jpg");
        let raw = dir.path().join("a.raf");
        db.insert_image(&raw, &[4; 32], 100).unwrap();
        let id = db.image_id_for_path(&raw).unwrap().unwrap();
        let face = db
            .insert_face_detection(id, [0.0, 0.0, 1.0, 1.0], &[1.0], 0.9)
            .unwrap();
        db.mark_face_skipped(face, true).unwrap();
        assert!(
            db.reconcile_imported_raw(&display, &[5; 32], 50, &raw, &[4; 32])
                .is_err()
        );
        assert_eq!(db.image_id_for_path(&raw).unwrap(), Some(id));
        assert!(db.faces_for_image(id).unwrap()[0].skipped);
        assert!(db.image_id_for_path(&display).unwrap().is_none());
    }
}
