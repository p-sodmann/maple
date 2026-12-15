//! BLAKE3 hashes of companion raw files (`images.raw_hash`, V22).
//!
//! The display file has always been content-addressed, which is what lets a
//! transfer check the bytes it receives. A companion raw was not, so a
//! truncated or corrupted RAF crossed a sync link unnoticed. Now each device
//! that holds a raw hashes it once and stamps the result, which replicates
//! like `hash`, and a receiver verifies a companion against it.
//!
//! One local writer: [`spawn_raw_hasher`] reads files outside the database
//! mutex, the way the metadata filler does, and covers every route by which a
//! raw reaches the library (card import, the scanner attaching a companion, a
//! restructure, a repair) without each of them hashing on its own. The only
//! other writer is [`Database::note_received_raw_hash`], for bytes a transfer
//! already hashed while streaming them in.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rusqlite::{params, OptionalExtension};

use crate::worker::{StopSignal, Wake, WorkerHandle};
use crate::{path_from_db, path_to_db, Database};

/// Rows hashed per database write.
const BATCH: usize = 32;
/// Pause between passes once every raw has a hash.
const IDLE: Duration = Duration::from_secs(300);
/// Longest a single raw read may take before it is abandoned for this pass.
const READ_BUDGET: Duration = Duration::from_secs(120);

impl Database {
    /// Local photos with a companion raw that has no hash yet, after `after`
    /// in id order, at most `limit`.
    pub fn raw_hashes_needed(&self, after: i64, limit: usize) -> anyhow::Result<Vec<(i64, PathBuf)>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, raw_path FROM images
             WHERE id > ?1 AND raw_hash IS NULL AND raw_path IS NOT NULL
               AND locality = 'local' AND status = 'present'
             ORDER BY id LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![after, limit as i64], |r| {
                Ok((r.get(0)?, path_from_db(r.get::<_, String>(1)?)))
            })?
            .collect::<rusqlite::Result<_>>()?;
        Ok(rows)
    }

    /// Store hashes computed from `(id, raw_path)` snapshots, stamping each
    /// row so the hash replicates. A row whose companion moved or was hashed
    /// meanwhile is left alone. Returns how many rows changed.
    pub fn record_raw_hashes(&self, hashes: &[(i64, PathBuf, [u8; 32])]) -> anyhow::Result<usize> {
        if hashes.is_empty() {
            return Ok(0);
        }
        // Reserve before the transaction: see `Database::delete_synced`.
        let stamps = hashes.iter().map(|_| self.stamp()).collect::<anyhow::Result<Vec<_>>>()?;
        let tx = self.conn.unchecked_transaction()?;
        let mut changed = 0;
        {
            let mut update = tx.prepare(
                "UPDATE images SET raw_hash = ?1, rev = ?2, rev_dev = ?3
                 WHERE id = ?4 AND raw_path = ?5 AND raw_hash IS NULL",
            )?;
            for ((id, raw_path, hash), (rev, rev_dev)) in hashes.iter().zip(stamps) {
                changed += update.execute(params![
                    hash.as_slice(),
                    rev,
                    rev_dev,
                    id,
                    path_to_db(raw_path)
                ])?;
            }
        }
        tx.commit()?;
        Ok(changed)
    }

    /// The companion hash this device expects for the photo `id`, if known.
    pub fn raw_hash_of(&self, id: i64) -> anyhow::Result<Option<[u8; 32]>> {
        Ok(self
            .conn
            .query_row("SELECT raw_hash FROM images WHERE id = ?1", params![id], |r| {
                r.get::<_, Option<[u8; 32]>>(0)
            })
            .optional()?
            .flatten())
    }

    /// Record the hash of a companion that arrived over sync, when the row
    /// had none to check it against. The bytes were accepted on the pairing's
    /// word; remembering what they were means a later transfer of the same
    /// file is checked. Stamped, like any other content fact.
    pub fn note_received_raw_hash(&self, id: i64, hash: &[u8; 32]) -> anyhow::Result<bool> {
        let (rev, rev_dev) = self.stamp()?;
        let changed = self.conn.execute(
            "UPDATE images SET raw_hash = ?1, rev = ?2, rev_dev = ?3
             WHERE id = ?4 AND raw_hash IS NULL",
            params![hash.as_slice(), rev, rev_dev, id],
        )?;
        Ok(changed > 0)
    }
}

/// Hash every local companion raw that has no hash yet, then wait.
pub fn spawn_raw_hasher(db: Arc<Mutex<Database>>) -> std::io::Result<WorkerHandle> {
    WorkerHandle::spawn("maple-raw-hasher", move |stop| {
        // A raw that cannot be read is retried on the next start, not every
        // pass: it is usually a permissions problem a log line explains.
        let mut unreadable = HashSet::new();
        let reads = maple_import::StallLimit::new(1);
        loop {
            hash_pass(&db, &stop, &reads, &mut unreadable);
            if stop.wait(IDLE) == Wake::Stopped {
                return;
            }
        }
    })
}

fn hash_pass(
    db: &Mutex<Database>,
    stop: &StopSignal,
    reads: &maple_import::StallLimit,
    unreadable: &mut HashSet<i64>,
) {
    let mut after = 0;
    loop {
        let batch = match crate::lock_db(db).raw_hashes_needed(after, BATCH) {
            Ok(batch) => batch,
            Err(e) => {
                tracing::warn!("Raw hasher: cannot list companions: {e:#}");
                return;
            }
        };
        let Some((last, _)) = batch.last() else { return };
        after = *last;

        let mut hashed = Vec::with_capacity(batch.len());
        for (id, raw) in batch {
            if stop.is_requested() {
                break;
            }
            if unreadable.contains(&id) {
                continue;
            }
            let path = raw.clone();
            match reads.run(READ_BUDGET, move || maple_import::content_hash(&path)) {
                maple_import::Budgeted::Done(Ok(hash)) => hashed.push((id, raw, hash)),
                maple_import::Budgeted::Done(Err(e)) => {
                    tracing::warn!("Raw hasher: cannot read {}: {e:#}", raw.display());
                    unreadable.insert(id);
                }
                maple_import::Budgeted::TimedOut | maple_import::Budgeted::Saturated => {
                    // The disk is not answering. Leave the rest for later
                    // rather than queueing more reads behind a stuck one.
                    tracing::warn!("Raw hasher: {} did not finish reading", raw.display());
                    unreadable.insert(id);
                    break;
                }
            }
        }
        // Written even when stopping, so finished work is not thrown away.
        match crate::lock_db(db).record_raw_hashes(&hashed) {
            Ok(n) if n > 0 => tracing::debug!("Raw hasher: hashed {n} companions"),
            Ok(_) => {}
            Err(e) => tracing::warn!("Raw hasher: cannot store hashes: {e:#}"),
        }
        if stop.is_requested() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_local_companions_once_and_stamps_them() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&dir.path().join("library.db")).unwrap();
        let jpg = dir.path().join("a.jpg");
        let raf = dir.path().join("a.raf");
        std::fs::write(&jpg, b"display").unwrap();
        std::fs::write(&raf, b"negative").unwrap();
        db.insert_image_with_raw(&jpg, &[1; 32], 7, Some(&raf)).unwrap();
        let id = db.image_id_for_path(&jpg).unwrap().unwrap();
        let before = db.collect_changes(0, 1000).unwrap().next_rev;

        let db = Arc::new(Mutex::new(db));
        hash_pass(&db, &StopSignal::new(), &maple_import::StallLimit::new(1), &mut HashSet::new());

        let db = crate::lock_db(&db);
        let expected = maple_import::content_hash(&raf).unwrap();
        assert_eq!(db.raw_hash_of(id).unwrap(), Some(expected));
        assert!(db.raw_hashes_needed(0, 10).unwrap().is_empty());
        let batch = db.collect_changes(before, 1000).unwrap();
        assert!(
            batch.rows.iter().any(|row| matches!(
                row,
                crate::sync::SyncRow::Image(img) if img.raw_hash == Some(expected)
            )),
            "the hash replicates"
        );
    }

    #[test]
    fn a_companion_that_moved_meanwhile_is_not_given_a_stale_hash() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&dir.path().join("library.db")).unwrap();
        let jpg = dir.path().join("a.jpg");
        db.insert_image_with_raw(&jpg, &[1; 32], 7, Some(&dir.path().join("a.raf"))).unwrap();
        let id = db.image_id_for_path(&jpg).unwrap().unwrap();
        let stale = [(id, dir.path().join("old.raf"), [9; 32])];
        assert_eq!(db.record_raw_hashes(&stale).unwrap(), 0);
        assert_eq!(db.raw_hash_of(id).unwrap(), None);
    }
}
