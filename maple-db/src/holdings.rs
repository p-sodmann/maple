//! Which devices hold each photo's file (`image_holdings`, V22).
//!
//! `images.status` stays machine-local and unstamped: the scanner flips it in
//! bulk, and a peer must never overwrite what this disk holds. What a peer
//! *does* need is the consequence — whether anyone can still supply the file
//! for a photo it lists as "held on <device>". So each device publishes one
//! stamped row per photo it keeps locally, and only ever its own rows.
//!
//! [`Database::publish_holdings`] is the only writer for this device. It
//! compares `status` with the published state and stamps only the rows that
//! differ, so an idle library costs one indexed query per scanner pass. Rows
//! for other devices arrive only through `apply_batch`.
//!
//! # Mass loss is withheld, not published
//!
//! A library on a detached drive can leave an empty mount point behind, and
//! the scanner then marks every photo missing. Locally that is harmless and
//! undone by the next scan after the drive returns. Published, it would tell
//! every peer that this device has lost its whole library. So a pass that
//! would report many new losses at once publishes none of them and logs why.
//! Files that come back are always published.

use rusqlite::params;

use crate::Database;

/// A pass reporting at least this many new losses…
const MASS_LOSS_MIN: usize = 50;
/// …that are also more than this fraction (1/N) of the local library is
/// withheld.
const MASS_LOSS_FRACTION: usize = 5;

/// What one [`Database::publish_holdings`] pass did.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct HoldingsReport {
    /// Rows inserted or changed, each with a fresh stamp.
    pub published: usize,
    /// New losses not published because the pass looked like a detached
    /// drive rather than deleted files.
    pub withheld: usize,
}

impl Database {
    /// Bring this device's `image_holdings` rows in line with `status` for
    /// every local photo.
    ///
    /// Stamped, so the change replicates. Call it after a scanner pass, never
    /// from code that only reports: it writes.
    pub fn publish_holdings(&self) -> anyhow::Result<HoldingsReport> {
        let device = self.device_id().to_owned();
        let changes: Vec<(i64, String, Option<String>)> = {
            let mut stmt = self.conn.prepare(
                "SELECT i.id, i.status, h.state
                 FROM images i
                 LEFT JOIN image_holdings h ON h.image_id = i.id AND h.device_id = ?1
                 WHERE i.locality = 'local'
                   AND i.status IN ('present', 'missing')
                   AND (h.id IS NULL OR h.state != i.status)
                 ORDER BY i.id",
            )?;
            stmt.query_map([&device], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
                .collect::<rusqlite::Result<_>>()?
        };
        if changes.is_empty() {
            return Ok(HoldingsReport::default());
        }

        let losses = changes.iter().filter(|(_, status, _)| status == "missing").count();
        let withhold_losses = losses >= MASS_LOSS_MIN && {
            let local: i64 = self.conn.query_row(
                "SELECT COUNT(*) FROM images WHERE locality = 'local'",
                [],
                |r| r.get(0),
            )?;
            losses * MASS_LOSS_FRACTION > local as usize
        };
        if withhold_losses {
            tracing::warn!(
                "Not publishing {losses} missing files to paired devices: too many at once to be \
                 deliberate. If the library drive is detached, reattach it; the next scan clears \
                 this."
            );
        }

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;
        let mut report = HoldingsReport::default();
        // Reserve before the transaction: see `Database::delete_synced`.
        let mut stamps = changes
            .iter()
            .filter(|(_, status, _)| !(withhold_losses && status == "missing"))
            .map(|_| self.stamp())
            .collect::<anyhow::Result<Vec<_>>>()?
            .into_iter();
        let tx = self.conn.unchecked_transaction()?;
        {
            let mut upsert = tx.prepare(
                "INSERT INTO image_holdings
                     (image_id, device_id, state, changed_at, guid, rev, rev_dev)
                 VALUES (?1, ?2, ?3, ?4, lower(hex(randomblob(16))), ?5, ?6)
                 ON CONFLICT(image_id, device_id) DO UPDATE SET
                     state = excluded.state, changed_at = excluded.changed_at,
                     rev = excluded.rev, rev_dev = excluded.rev_dev",
            )?;
            for (id, status, _) in &changes {
                if withhold_losses && status == "missing" {
                    report.withheld += 1;
                    continue;
                }
                let (rev, rev_dev) = stamps.next().expect("one stamp per published row");
                upsert.execute(params![id, device, status, now, rev, rev_dev])?;
                report.published += 1;
            }
        }
        tx.commit()?;
        Ok(report)
    }
}

/// Remote photos listed here, and how many of them are lost.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RemoteCounts {
    /// Every row whose file is on another device, lost or not.
    pub remote: i64,
    /// Rows whose every holder reports the file missing.
    pub lost: i64,
}

impl Database {
    /// Counts for the library header's "Hide Remote" and "Lost" toggles.
    pub fn remote_counts(&self) -> anyhow::Result<RemoteCounts> {
        let (remote, lost) = self.conn.query_row(
            &format!(
                "SELECT COUNT(*), COALESCE(SUM({}), 0) FROM images i
                 WHERE i.locality = 'remote' AND i.status = 'present'",
                crate::listing::LOST_PREDICATE
            ),
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        Ok(RemoteCounts { remote, lost })
    }

    /// Every lost photo in the library, for "Remove lost photos".
    pub fn lost_photo_ids(&self) -> anyhow::Result<Vec<i64>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT i.id FROM images i WHERE i.status = 'present' AND {} ORDER BY i.id",
            crate::listing::LOST_PREDICATE
        ))?;
        let ids = stmt.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
        Ok(ids)
    }

    /// Delete the photos among `ids` that are lost, and only those, with
    /// tombstones for them and their replicated children.
    ///
    /// The user's explicit decision, never automatic: a lost photo keeps its
    /// collections, faces and description until someone removes it, and a
    /// file that turns up again brings it back. The predicate is re-checked
    /// here rather than trusted from the caller's (possibly stale) grid.
    /// Returns how many photos were removed.
    pub fn remove_lost_photos(&self, ids: &[i64]) -> anyhow::Result<usize> {
        let mut lost = Vec::new();
        let mut collections = Vec::new();
        let mut persons = Vec::new();
        {
            let mut check = self.conn.prepare(&format!(
                "SELECT 1 FROM images i WHERE i.id = ?1 AND {}",
                crate::listing::LOST_PREDICATE
            ))?;
            let mut in_collections = self
                .conn
                .prepare("SELECT collection_id FROM collection_images WHERE image_id = ?1")?;
            let mut people = self.conn.prepare(
                "SELECT DISTINCT person_id FROM face_detections
                 WHERE image_id = ?1 AND person_id IS NOT NULL",
            )?;
            for &id in ids {
                if !check.exists([id])? {
                    continue;
                }
                lost.push(id);
                for c in in_collections.query_map([id], |r| r.get::<_, i64>(0))? {
                    collections.push(c?);
                }
                for p in people.query_map([id], |r| r.get::<_, i64>(0))? {
                    persons.push(p?);
                }
            }
        }
        self.delete_synced("images", &lost)?;

        // Derived values, refreshed once each after the delete commits.
        collections.sort_unstable();
        collections.dedup();
        self.refresh_collection_covers(collections);
        persons.sort_unstable();
        persons.dedup();
        for person in persons {
            if let Err(err) = self.update_person_representative(person) {
                tracing::warn!("refreshing person {person} after removing lost photos: {err}");
            }
        }
        Ok(lost.len())
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::*;

    fn library() -> (tempfile::TempDir, Database) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&dir.path().join("library.db")).unwrap();
        (dir, db)
    }

    fn holdings(db: &Database) -> Vec<(String, String)> {
        db.conn
            .prepare(
                "SELECT i.filename, h.state FROM image_holdings h
                 JOIN images i ON i.id = h.image_id ORDER BY i.filename",
            )
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    }

    fn insert(db: &Database, n: usize) -> Vec<PathBuf> {
        (0..n)
            .map(|i| {
                let path = PathBuf::from(format!("/photos/{i:04}.jpg"));
                let mut hash = [0u8; 32];
                hash[..8].copy_from_slice(&(i as u64).to_le_bytes());
                db.insert_image(&path, &hash, 10).unwrap();
                path
            })
            .collect()
    }

    #[test]
    fn publishes_each_local_photo_once_and_then_only_changes() {
        let (_dir, db) = library();
        let paths = insert(&db, 2);

        assert_eq!(db.publish_holdings().unwrap().published, 2);
        assert_eq!(
            holdings(&db),
            [("0000.jpg".into(), "present".into()), ("0001.jpg".into(), "present".into())]
        );
        assert_eq!(db.publish_holdings().unwrap(), HoldingsReport::default(), "idle pass");

        let before = db.collect_changes(0, 1000).unwrap().next_rev;
        db.mark_missing(&paths[1]).unwrap();
        assert_eq!(db.publish_holdings().unwrap().published, 1);
        assert_eq!(holdings(&db)[1].1, "missing");
        let batch = db.collect_changes(before, 1000).unwrap();
        assert!(
            batch.rows.iter().any(|row| matches!(
                row,
                crate::sync::SyncRow::ImageHolding(h)
                    if h.state == crate::sync::HoldingState::Missing
            )),
            "the loss replicates"
        );

        db.mark_present(&paths[1]).unwrap();
        assert_eq!(db.publish_holdings().unwrap().published, 1);
        assert_eq!(holdings(&db)[1].1, "present");
    }

    #[test]
    fn relayed_photos_are_not_claimed() {
        let (_dir, db) = library();
        insert(&db, 1);
        db.conn
            .execute(
                "INSERT INTO images(path, hash, file_size, added_at, status, filename, guid, rev,
                                    rev_dev, locality, origin_device)
                 VALUES ('/elsewhere/x.jpg', ?1, 1, 1, 'present', 'x.jpg', 'g-x', 1, 'peer',
                         'remote', 'peer')",
                [[9u8; 32].as_slice()],
            )
            .unwrap();
        db.publish_holdings().unwrap();
        assert_eq!(holdings(&db), [("0000.jpg".into(), "present".into())]);
    }

    #[test]
    fn a_detached_drive_is_not_published_as_lost() {
        let (_dir, db) = library();
        let paths = insert(&db, 100);
        db.publish_holdings().unwrap();

        // An empty mount point: every file vanishes in one pass.
        for path in &paths {
            db.mark_missing(path).unwrap();
        }
        let report = db.publish_holdings().unwrap();
        assert_eq!(report, HoldingsReport { published: 0, withheld: 100 });
        assert!(holdings(&db).iter().all(|(_, state)| state == "present"));

        // The drive returns; nothing was published, so nothing to undo.
        for path in &paths {
            db.mark_present(path).unwrap();
        }
        assert_eq!(db.publish_holdings().unwrap(), HoldingsReport::default());
    }

    #[test]
    fn an_ordinary_deletion_is_published() {
        let (_dir, db) = library();
        let paths = insert(&db, 100);
        db.publish_holdings().unwrap();
        db.mark_missing(Path::new(&paths[3])).unwrap();
        assert_eq!(
            db.publish_holdings().unwrap(),
            HoldingsReport { published: 1, withheld: 0 }
        );
    }

    /// A remote row with the given holdings states, as a peer would have
    /// replicated it.
    fn relayed(db: &Database, name: &str, states: &[&str]) -> i64 {
        db.conn
            .execute(
                "INSERT INTO images(path, hash, file_size, added_at, status, filename, guid, rev,
                                    rev_dev, locality, origin_device)
                 VALUES (?1, randomblob(32), 1, 1, 'present', ?2, ?2, 1, 'peer', 'remote', 'peer')",
                rusqlite::params![format!("/peer/{name}"), name],
            )
            .unwrap();
        let id = db.conn.last_insert_rowid();
        for (n, state) in states.iter().enumerate() {
            db.conn
                .execute(
                    "INSERT INTO image_holdings(image_id, device_id, state, changed_at, guid, rev,
                                                rev_dev)
                     VALUES (?1, ?2, ?3, 0, ?4, 1, ?2)",
                    rusqlite::params![id, format!("dev{n}"), state, format!("{name}-{n}")],
                )
                .unwrap();
        }
        id
    }

    #[test]
    fn only_photos_every_holder_lost_are_lost() {
        let (_dir, db) = library();
        insert(&db, 1);
        let lost = relayed(&db, "lost", &["missing", "missing"]);
        let half = relayed(&db, "half", &["missing", "present"]);
        let unknown = relayed(&db, "unknown", &[]);

        assert_eq!(db.remote_counts().unwrap(), RemoteCounts { remote: 3, lost: 1 });
        let listed = db
            .search_images(&crate::SearchQuery::default().with_lost_only(true))
            .unwrap();
        assert_eq!(listed.iter().map(|r| r.id).collect::<Vec<_>>(), [lost]);
        assert!(listed[0].lost);

        // The caller's list is checked, not trusted.
        assert_eq!(db.remove_lost_photos(&[lost, half, unknown]).unwrap(), 1);
        assert_eq!(db.remote_counts().unwrap(), RemoteCounts { remote: 2, lost: 0 });
        let tombstoned: i64 = db
            .conn
            .query_row(
                "SELECT COUNT(*) FROM sync_tombstones WHERE guid IN ('lost', 'lost-0', 'lost-1')",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(tombstoned, 3, "the photo and both holdings");
    }

    #[test]
    fn deleting_a_photo_tombstones_its_holdings() {
        let (_dir, db) = library();
        insert(&db, 1);
        db.publish_holdings().unwrap();
        let (id, guid): (i64, String) = db
            .conn
            .query_row("SELECT image_id, guid FROM image_holdings", [], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .unwrap();
        db.delete_synced("images", &[id]).unwrap();
        let entity: String = db
            .conn
            .query_row("SELECT entity FROM sync_tombstones WHERE guid = ?1", [guid], |r| r.get(0))
            .unwrap();
        assert_eq!(entity, "image_holdings");
    }
}
