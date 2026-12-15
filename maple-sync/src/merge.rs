//! Applying a peer's batch, and the local bookkeeping that has to follow it.
//!
//! [`Database::apply_batch`](maple_db::Database::apply_batch) deliberately
//! *reports* what changed rather than acting on it: it is a transaction over
//! replicated rows, and recomputing a person's centroid inside that
//! transaction would drag ONNX-shaped work into a lock the whole UI waits on.
//!
//! But the recomputation is not optional. `persons.centroid_embedding`,
//! `representative_face_id`, `collections.centroid_embedding` and
//! `representative_image_id` are all derived from *local rowids* and are
//! never synced (§3.3). After a merge changes which faces belong to a person,
//! the stored centroid describes a set that no longer exists — face matching
//! would keep scoring against it until something else happened to touch that
//! person.
//!
//! So both directions — the master applying a push, the servant applying a
//! pull — funnel through [`apply_and_refresh`], and neither gets to forget.

use maple_db::sync::SyncBatch;
use maple_db::{ApplyReport, Database};

/// Merge `batch`, then rebuild every derived value the merge invalidated.
///
/// A failure to refresh is logged rather than propagated: the rows are
/// already committed, the derived values are a cache, and returning an error
/// here would make the caller re-send a batch that landed successfully.
/// `origin` is the device the batch arrived from. It is recorded on any image
/// row the merge has to *create*, so a relay servant knows which master to
/// ask for that photo's pixels — see `images.origin_device` (V20).
pub fn apply_and_refresh(
    db: &Database,
    batch: &SyncBatch,
    origin: &str,
) -> anyhow::Result<ApplyReport> {
    let report = db.apply_batch_from(batch, Some(origin))?;

    for person_id in &report.touched_persons {
        if let Err(e) = db.update_person_representative(*person_id) {
            tracing::warn!("sync: could not refresh person {person_id} after merge: {e}");
        }
    }
    db.refresh_collection_covers(report.touched_collections.iter().copied());

    Ok(report)
}

/// Whether a watermark may advance past this batch.
///
/// Deferred rows are ones whose mandatory parent has not arrived yet. They
/// are re-sent on the next pass — but only if the sender still considers them
/// unsent. Advancing the watermark over a deferred row loses it silently and
/// permanently, which is the worst failure mode this protocol has, so the
/// rule gets a name rather than being an `if` buried in two call sites.
pub fn may_advance(report: &ApplyReport) -> bool {
    report.deferred == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cascading_image_delete_invalidates_the_cover_before_links_disappear() {
        use maple_db::sync::{Entity, Stamp, SyncRow, Tombstone};

        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&dir.path().join("library.db")).unwrap();
        let cid = db.create_collection("Trip", "#fff", None).unwrap();
        let path = dir.path().join("photo.jpg");
        db.insert_image(&path, &[1; 32], 5).unwrap();
        db.add_image_to_collection(cid, db.image_id_for_path(&path).unwrap().unwrap()).unwrap();
        let changes = db.collect_changes(0, 100).unwrap();
        let guid = changes.rows.into_iter().find_map(|r| match r {
            SyncRow::Image(image) => Some(image.guid),
            _ => None,
        }).unwrap();
        let batch = SyncBatch {
            tombstones: vec![Tombstone {
                guid,
                entity: Entity::Image,
                stamp: Stamp::new(changes.next_rev + 1, "peer"),
            }],
            ..Default::default()
        };
        let report = apply_and_refresh(&db, &batch, "peer").unwrap();
        assert_eq!(report.touched_collections, vec![cid]);
        assert_eq!(db.all_collections_with_representatives().unwrap()[0].image_id, None);
    }

    #[test]
    fn remote_edits_refresh_the_cover_without_stamping_it() {
        let dir = tempfile::tempdir().unwrap();
        let origin = Database::open(&dir.path().join("origin.db")).unwrap();
        let peer = Database::open(&dir.path().join("peer.db")).unwrap();
        let cid = origin.create_collection("Trip", "#fff", None).unwrap();
        let path = dir.path().join("photo.jpg");
        origin.insert_image(&path, &[1; 32], 5).unwrap();
        let image = origin.image_id_for_path(&path).unwrap().unwrap();
        origin.add_image_to_collection(cid, image).unwrap();
        let batch = origin.collect_changes(0, 100).unwrap();
        apply_and_refresh(&peer, &batch, origin.device_id()).unwrap();
        let cover = || peer.all_collections_with_representatives().unwrap()[0].image_id;
        assert!(cover().is_some());
        assert!(peer.collect_changes(batch.next_rev, 100).unwrap().rows.is_empty());

        origin.remove_image_from_collection(cid, image).unwrap();
        let removal = origin.collect_changes(batch.next_rev, 100).unwrap();
        apply_and_refresh(&peer, &removal, origin.device_id()).unwrap();
        assert_eq!(cover(), None);
    }

    #[test]
    fn a_clean_apply_advances_the_watermark() {
        assert!(may_advance(&ApplyReport::default()));
    }

    #[test]
    fn a_deferred_row_pins_the_watermark() {
        let report = ApplyReport {
            inserted: 40,
            deferred: 1,
            ..ApplyReport::default()
        };
        assert!(
            !may_advance(&report),
            "one deferred row is enough — advancing past it loses it forever"
        );
    }
}
