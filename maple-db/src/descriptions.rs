//! AI descriptions (`ai_descriptions`): what the describer still has to do
//! and what it wrote.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::params;

use crate::{path_from_db, Database};

impl Database {
    // ── AI description operations ─────────────────────────────────

    /// Return `(id, path)` for all present images that have no description
    /// from `model_id` yet.  Used by `spawn_ai_tagger`.
    ///
    /// Restricted to `locality = 'local'`: a relayed row's `path` names a file
    /// on the device that holds it, and this work opens the file.
    pub fn images_needing_ai_description(
        &self,
        model_id: &str,
    ) -> anyhow::Result<Vec<(i64, PathBuf)>> {
        let mut stmt = self.conn.prepare(
            "SELECT i.id, i.path
             FROM images i
             WHERE i.status = 'present' AND i.locality = 'local'
               AND NOT EXISTS (
                   SELECT 1 FROM ai_descriptions ad
                   WHERE ad.image_id = i.id AND ad.model_id = ?1
               )",
        )?;
        let rows = stmt
            .query_map(params![model_id], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    path_from_db(row.get::<_, String>(1)?),
                ))
            })?
            .collect::<rusqlite::Result<_>>()?;
        Ok(rows)
    }

    /// Store (or replace) an AI-generated description for one image/model pair.
    pub fn insert_ai_description(
        &self,
        image_id: i64,
        model_id: &str,
        description: &str,
    ) -> anyhow::Result<()> {
        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;
        let (rev, rev_dev) = self.stamp()?;
        let guid = self.new_guid()?;
        self.conn.execute(
            "INSERT INTO ai_descriptions
                 (image_id, model_id, description, created_at, guid, rev, rev_dev)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(image_id, model_id) DO UPDATE SET
                 description = excluded.description,
                 created_at  = excluded.created_at,
                 rev         = excluded.rev,
                 rev_dev     = excluded.rev_dev",
            params![image_id, model_id, description, created_at, guid, rev, rev_dev],
        )?;
        Ok(())
    }

    /// Retrieve the AI description for a specific image/model pair, if any.
    pub fn ai_description_for_image(
        &self,
        image_id: i64,
        model_id: &str,
    ) -> anyhow::Result<Option<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT description FROM ai_descriptions
             WHERE image_id = ?1 AND model_id = ?2",
        )?;
        let mut rows = stmt.query(params![image_id, model_id])?;
        Ok(rows.next()?.map(|r| r.get::<_, String>(0)).transpose()?)
    }

    /// Return all `(model_id, description)` pairs for `image_id`, ordered by
    /// `created_at` ascending.  Used by the detail window info popup.
    pub fn ai_descriptions_for_image(
        &self,
        image_id: i64,
    ) -> anyhow::Result<Vec<(String, String)>> {
        let mut stmt = self.conn.prepare(
            "SELECT model_id, description FROM ai_descriptions
             WHERE image_id = ?1
             ORDER BY created_at ASC",
        )?;
        let rows = stmt
            .query_map(params![image_id], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?
            .collect::<rusqlite::Result<_>>()?;
        Ok(rows)
    }

    /// Delete every row in `ai_descriptions`.  The sentence-embedding
    /// invalidation triggers cascade automatically.  Returns the number of
    /// rows deleted.
    pub fn clear_all_ai_descriptions(&self) -> anyhow::Result<usize> {
        // A deliberate user action, so it has to propagate — otherwise the
        // next sync refills the table from a peer that still has them.
        let stamp = self.stamp()?;
        let tx = self.conn.unchecked_transaction()?;
        let n = Self::clear_synced_table(&tx, "ai_descriptions", stamp)?;
        tx.commit()?;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn unreadable_image_path_fails_both_background_work_lists() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&dir.path().join("library.db")).unwrap();
        db.insert_image(Path::new("one.jpg"), &[1; 32], 10).unwrap();
        db.insert_image(Path::new("two.jpg"), &[2; 32], 10).unwrap();
        db.conn.execute("UPDATE images SET path = x'ff' WHERE path = 'two.jpg'", []).unwrap();
        assert!(db.images_needing_ai_description("test").is_err());
        assert!(db.images_needing_face_detection().is_err());

        db.conn.execute("UPDATE images SET path = 'two.jpg' WHERE path = x'ff'", []).unwrap();
        assert_eq!(db.images_needing_ai_description("test").unwrap().len(), 2);
        assert_eq!(db.images_needing_face_detection().unwrap().len(), 2);
    }
}
