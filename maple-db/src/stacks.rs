//! Perceptual hashes and embeddings (`image_hashes`) and the stacks built
//! from them.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{OptionalExtension, params};

use crate::{Database, LibraryImage, path_from_db, row_to_library_image};

/// `(image_id, path, content_hash)` — returned by [`Database::images_without_hash`].
type ImageHashCandidate = (i64, PathBuf, Option<[u8; 32]>);
/// `(image_id, hash_blob, stack_id)` — returned by [`Database::images_with_hash_and_stack`].
pub(crate) type ImageHashStackRow = (i64, Vec<u8>, Option<i64>);

impl Database {
    // ── Image hash operations ─────────────────────────────────────

    /// Store a perceptual hash or embedding for `image_id` under `algorithm`.
    /// Overwrites any existing row for the same `(image_id, algorithm)` pair.
    pub fn insert_image_hash(
        &self,
        image_id: i64,
        algorithm: &str,
        hash_blob: &[u8],
    ) -> anyhow::Result<()> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;
        self.conn.execute(
            "INSERT OR REPLACE INTO image_hashes (image_id, algorithm, hash_blob, created_at)
             VALUES (?1, ?2, ?3, ?4)",
            params![image_id, algorithm, hash_blob, now],
        )?;
        Ok(())
    }

    /// Count images that have no hash for `algorithm`.
    ///
    /// Restricted to `locality = 'local'`: a relayed row's `path` names a file
    /// on the device that holds it, and this work opens the file.
    pub fn count_images_without_hash(&self, algorithm: &str) -> anyhow::Result<usize> {
        let n: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM images
             WHERE status = 'present' AND locality = 'local'
               AND id NOT IN (
                   SELECT image_id FROM image_hashes WHERE algorithm = ?1
               )",
            params![algorithm],
            |r| r.get(0),
        )?;
        Ok(n as usize)
    }

    /// Return up to `limit` images that have no hash for `algorithm`.
    /// Used by the background hasher to find pending work.
    ///
    /// Restricted to `locality = 'local'`: a relayed row's `path` names a file
    /// on the device that holds it, and this work opens the file.
    pub fn images_without_hash(
        &self,
        algorithm: &str,
        limit: usize,
    ) -> anyhow::Result<Vec<ImageHashCandidate>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT id, path, hash FROM images
             WHERE status = 'present' AND locality = 'local'
               AND id NOT IN (
                   SELECT image_id FROM image_hashes WHERE algorithm = ?1
               )
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![algorithm, limit as i64], |r| {
                let id: i64 = r.get(0)?;
                let path: String = r.get(1)?;
                let hash_bytes: Option<Vec<u8>> = r.get(2)?;
                let hash = hash_bytes.and_then(|bytes| bytes.try_into().ok());
                Ok((id, path_from_db(path), hash))
            })?
            .collect::<rusqlite::Result<_>>()?;
        Ok(rows)
    }

    /// Return all `(image_id, hash_blob)` rows for `algorithm`.
    /// Used by the stacker to compare all hashed images.
    pub fn images_with_hash(&self, algorithm: &str) -> anyhow::Result<Vec<(i64, Vec<u8>)>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT image_id, hash_blob FROM image_hashes WHERE algorithm = ?1")?;
        let rows = stmt
            .query_map(params![algorithm], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?))
            })?
            .collect::<rusqlite::Result<_>>()?;
        Ok(rows)
    }

    /// Return all `(image_id, hash_blob, stack_id)` rows for `algorithm`.
    /// Used by the stacker to seed existing cluster state.
    pub fn images_with_hash_and_stack(
        &self,
        algorithm: &str,
    ) -> anyhow::Result<Vec<ImageHashStackRow>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT ih.image_id, ih.hash_blob, i.stack_id
             FROM image_hashes ih
             JOIN images i ON i.id = ih.image_id
             WHERE ih.algorithm = ?1",
        )?;
        let rows = stmt
            .query_map(params![algorithm], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, Vec<u8>>(1)?,
                    r.get::<_, Option<i64>>(2)?,
                ))
            })?
            .collect::<rusqlite::Result<_>>()?;
        Ok(rows)
    }

    // ── Stack operations ─────────────────────────────────────────

    /// Create a new stack and return its id.
    pub fn create_stack(&self) -> anyhow::Result<i64> {
        self.insert_stack(&self.stamp()?)
    }

    fn insert_stack(&self, stamp: &(i64, String)) -> anyhow::Result<i64> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;
        let (rev, rev_dev) = stamp;
        let guid = self.new_guid()?;
        let inserted = self.conn.execute(
            "INSERT INTO stacks (created_at, guid, rev, rev_dev) VALUES (?1, ?2, ?3, ?4)",
            params![now, guid, rev, rev_dev],
        )?;
        anyhow::ensure!(inserted == 1, "stack creation was rejected");
        Ok(self.conn.last_insert_rowid())
    }

    /// Apply one similarity component, returning the id only for a new stack.
    /// Comparisons happen without the library mutex, so even the members
    /// already in the chosen stack must still match the original snapshot.
    pub(crate) fn apply_stack_component(
        &self,
        algorithm: &str,
        members: &[&ImageHashStackRow],
    ) -> anyhow::Result<Option<i64>> {
        let existing = members.iter().find_map(|row| row.2);
        if members.len() < 2 || (existing.is_some() && members.iter().all(|row| row.2 == existing))
        {
            return Ok(None);
        }

        // Reserve before opening the transaction. One revision keeps the
        // new stack and its assignments together across sync batch limits.
        let stamp = self.stamp()?;
        let tx = self.conn.unchecked_transaction()?;
        {
            let mut check = tx.prepare(
                "SELECT EXISTS (
                    SELECT 1 FROM images i JOIN image_hashes h ON h.image_id = i.id
                    WHERE i.id = ?1 AND i.stack_id IS ?2 AND h.algorithm = ?3 AND h.hash_blob = ?4
                 )",
            )?;
            for &(id, blob, expected) in members {
                let current: bool =
                    check.query_row(params![id, expected, algorithm, blob], |row| row.get(0))?;
                anyhow::ensure!(current, "image {id} changed during stack comparison");
            }
        }

        let canonical = match existing {
            Some(id) => id,
            None => self.insert_stack(&stamp)?,
        };
        {
            let mut assign = tx.prepare(
                "UPDATE images SET stack_id = ?1, rev = ?2, rev_dev = ?3
                 WHERE id = ?4 AND stack_id IS ?5",
            )?;
            for &(id, _, expected) in members {
                if *expected != Some(canonical) {
                    let changed =
                        assign.execute(params![canonical, stamp.0, stamp.1, id, expected])?;
                    anyhow::ensure!(
                        changed == 1,
                        "failed to assign image {id} to stack {canonical}"
                    );
                }
            }
        }
        tx.commit()?;
        Ok(existing.is_none().then_some(canonical))
    }

    /// Assign `image_id` to `stack_id`.  Pass `None` to remove from any stack.
    pub fn set_image_stack(&self, image_id: i64, stack_id: Option<i64>) -> anyhow::Result<()> {
        let (rev, rev_dev) = self.stamp()?;
        self.conn.execute(
            "UPDATE images SET stack_id = ?1, rev = ?2, rev_dev = ?3 WHERE id = ?4",
            params![stack_id, rev, rev_dev, image_id],
        )?;
        Ok(())
    }

    /// Return all images belonging to `stack_id`, ordered by id (oldest first).
    pub fn images_in_stack(&self, stack_id: i64) -> anyhow::Result<Vec<LibraryImage>> {
        let mut stmt = self.conn.prepare_cached(&format!(
            "SELECT {} FROM images i
             WHERE i.stack_id = ?1 AND i.status = 'present'
             ORDER BY i.id ASC",
            crate::listing::IMAGE_COLUMNS,
        ))?;
        let rows = stmt
            .query_map(params![stack_id], row_to_library_image)?
            .collect::<rusqlite::Result<_>>()?;
        Ok(rows)
    }

    /// Set the cover (favourite) image for a stack.
    /// The cover is used as the grid thumbnail for the stack.
    pub fn set_stack_cover(&self, stack_id: i64, image_id: i64) -> anyhow::Result<()> {
        let (rev, rev_dev) = self.stamp()?;
        self.conn.execute(
            "UPDATE stacks SET cover_image_id = ?1, rev = ?2, rev_dev = ?3 WHERE id = ?4",
            params![image_id, rev, rev_dev, stack_id],
        )?;
        Ok(())
    }

    /// Remove `image_id` from its stack.
    ///
    /// If after removal the stack has fewer than 2 images, the remaining
    /// images are also unstacked and the stack row is deleted.
    pub fn remove_from_stack(&self, image_id: i64) -> anyhow::Result<()> {
        // Find the stack this image belongs to.
        let stack_id: Option<i64> = self
            .conn
            .query_row(
                "SELECT stack_id FROM images WHERE id = ?1",
                params![image_id],
                |r| r.get(0),
            )
            .optional()?
            .flatten();

        let Some(stack_id) = stack_id else {
            return Ok(()); // not stacked
        };

        // Remove this image from the stack.
        let (rev, rev_dev) = self.stamp()?;
        let remaining_stamp = self.stamp()?;
        let deletion_stamp = self.stamp()?;
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "UPDATE images SET stack_id = NULL, rev = ?1, rev_dev = ?2 WHERE id = ?3",
            params![rev, rev_dev, image_id],
        )?;

        // If fewer than 2 images remain, disband the whole stack.
        let remaining: i64 = tx.query_row(
            "SELECT COUNT(*) FROM images WHERE stack_id = ?1 AND status = 'present'",
            params![stack_id],
            |r| r.get(0),
        )?;

        if remaining < 2 {
            let (rev, rev_dev) = remaining_stamp;
            tx.execute(
                "UPDATE images SET stack_id = NULL, rev = ?1, rev_dev = ?2 WHERE stack_id = ?3",
                params![rev, rev_dev, stack_id],
            )?;
            Self::tombstone(&tx, "stacks", &[stack_id], deletion_stamp)?;
            tx.execute("DELETE FROM stacks WHERE id = ?1", params![stack_id])?;
        }

        tx.commit()?;
        Ok(())
    }

    // ── Debug / similarity query ─────────────────────────────────

    /// Return the raw hash blob stored for `image_id` under `algorithm`, if any.
    pub fn hash_blob_for_image(
        &self,
        image_id: i64,
        algorithm: &str,
    ) -> anyhow::Result<Option<Vec<u8>>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT hash_blob FROM image_hashes WHERE image_id = ?1 AND algorithm = ?2",
        )?;
        let result = stmt
            .query_row(params![image_id, algorithm], |r| r.get(0))
            .optional()?;
        Ok(result)
    }

    /// Compute cosine similarity between two images' stored embeddings under
    /// `algorithm`.
    ///
    /// Returns `None` if either image has no stored embedding for that
    /// algorithm.
    pub fn similarity_for_images(
        &self,
        id_a: i64,
        id_b: i64,
        algorithm: &str,
    ) -> anyhow::Result<Option<f32>> {
        let blob_a = self.hash_blob_for_image(id_a, algorithm)?;
        let blob_b = self.hash_blob_for_image(id_b, algorithm)?;
        let (Some(a), Some(b)) = (blob_a, blob_b) else {
            return Ok(None);
        };
        let ea: Vec<f32> = a
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let eb: Vec<f32> = b
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        Ok(Some(crate::models::image_cosine_similarity(&ea, &eb)))
    }

    /// Return all distinct algorithm keys currently stored in `image_hashes`.
    pub fn stored_algorithms(&self) -> anyhow::Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT DISTINCT algorithm FROM image_hashes ORDER BY algorithm")?;
        let rows = stmt
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        Ok(rows)
    }
}
