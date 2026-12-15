//! Merge-engine tests.
//!
//! Every test drives *two* real databases and syncs between them, because the
//! properties that matter here — convergence, and agreeing on a winner
//! without coordinating — are only observable with two independent clocks and
//! two independent device ids.

use std::path::PathBuf;

use super::wire::{Entity, Stamp, SyncBatch};
use crate::sync::collect::{DEFAULT_MAX_REVS, MAX_REVS_LIMIT};
use crate::Database;

// ── Harness ─────────────────────────────────────────────────────

/// Two libraries standing in for a workstation and a laptop.
struct Pair {
    _dir: tempfile::TempDir,
    a: Database,
    b: Database,
    /// Watermarks: how far each side has consumed of the other.
    a_seen: i64,
    b_seen: i64,
}

impl Pair {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let a = Database::open(&dir.path().join("a.db")).unwrap();
        let b = Database::open(&dir.path().join("b.db")).unwrap();
        assert_ne!(a.device_id(), b.device_id(), "each install is its own device");
        Self { _dir: dir, a, b, a_seen: 0, b_seen: 0 }
    }

    /// Push everything new from A into B.
    fn a_to_b(&mut self) -> crate::ApplyReport {
        let batch = self.a.collect_changes(self.b_seen, DEFAULT_MAX_REVS).unwrap();
        let report = self.b.apply_batch(&batch).unwrap();
        self.b_seen = batch.next_rev;
        report
    }

    fn b_to_a(&mut self) -> crate::ApplyReport {
        let batch = self.b.collect_changes(self.a_seen, DEFAULT_MAX_REVS).unwrap();
        let report = self.a.apply_batch(&batch).unwrap();
        self.a_seen = batch.next_rev;
        report
    }

    /// Exchange in both directions until neither side has anything left.
    fn converge(&mut self) {
        for _ in 0..8 {
            let x = self.a_to_b();
            let y = self.b_to_a();
            if !x.changed() && !y.changed() {
                return;
            }
        }
        panic!("sync did not settle — the two sides are trading edits forever");
    }
}

fn hash(seed: u8) -> [u8; 32] {
    [seed; 32]
}

fn add_photo(db: &Database, name: &str, seed: u8) -> i64 {
    let path = PathBuf::from(format!("/photos/{name}"));
    db.insert_image(&path, &hash(seed), 1024).unwrap();
    db.image_id_for_path(&path).unwrap().unwrap()
}

fn collection_names(db: &Database) -> Vec<String> {
    let mut stmt = db
        .conn
        .prepare("SELECT name FROM collections ORDER BY name")
        .unwrap();
    let names = stmt
        .query_map([], |r| r.get::<_, String>(0))
        .unwrap()
        .filter_map(|r| r.ok())
        .collect();
    names
}

fn person_name(db: &Database, guid: &str) -> Option<String> {
    db.conn
        .query_row(
            "SELECT name FROM persons WHERE guid = ?1",
            rusqlite::params![guid],
            |r| r.get(0),
        )
        .ok()
}

fn guid_of(db: &Database, table: &str, id: i64) -> String {
    db.conn
        .query_row(
            &format!("SELECT guid FROM {table} WHERE id = ?1"),
            rusqlite::params![id],
            |r| r.get(0),
        )
        .unwrap()
}

fn count(db: &Database, table: &str) -> i64 {
    db.conn
        .query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |r| r.get(0))
        .unwrap()
}

// ── Basic replication ───────────────────────────────────────────

#[test]
fn a_collection_created_on_one_device_appears_on_the_other() {
    let mut p = Pair::new();
    p.a.create_collection("Iceland", "#3584e4", None).unwrap();

    p.converge();

    assert_eq!(collection_names(&p.b), vec!["Iceland"]);
}

#[test]
fn nothing_to_sync_produces_an_empty_batch() {
    let p = Pair::new();
    let batch = p.a.collect_changes(0, DEFAULT_MAX_REVS).unwrap();
    // A fresh library has no rows at all, so the watermark must not move.
    assert!(batch.is_empty());
    assert_eq!(batch.next_rev, 0);
}

#[test]
fn applying_the_same_batch_twice_changes_nothing_the_second_time() {
    let p = Pair::new();
    p.a.create_collection("Iceland", "#3584e4", None).unwrap();
    add_photo(&p.a, "a.jpg", 1);

    let batch = p.a.collect_changes(0, DEFAULT_MAX_REVS).unwrap();
    let first = p.b.apply_batch(&batch).unwrap();
    let second = p.b.apply_batch(&batch).unwrap();

    assert!(first.changed());
    // Re-delivery happens routinely — a dropped connection re-sends from the
    // last acknowledged watermark — so it has to be a no-op, not a duplicate.
    assert!(!second.changed());
    assert_eq!(second.stale, batch.rows.len());
    assert_eq!(count(&p.b, "collections"), 1);
    assert_eq!(count(&p.b, "images"), 1);
}

#[test]
fn a_received_row_is_not_echoed_back() {
    let mut p = Pair::new();
    p.a.create_collection("Iceland", "#3584e4", None).unwrap();
    p.converge();

    // B stamped nothing of its own, so a pull from B must be empty. If apply
    // re-stamped received rows with B's clock, this would loop forever.
    let back = p.b.collect_changes(p.a_seen, DEFAULT_MAX_REVS).unwrap();
    assert!(back.rows.is_empty(), "B echoed rows it merely received");
}

// ── Conflict resolution ─────────────────────────────────────────

#[test]
fn concurrent_edits_converge_on_one_winner() {
    let mut p = Pair::new();
    let pid = p.a.upsert_person("Ada").unwrap();
    let guid = guid_of(&p.a, "persons", pid);
    p.converge();

    // Both rename the same person while disconnected.
    p.a.rename_person(pid, "Ada Lovelace").unwrap();
    let b_id = p
        .b
        .conn
        .query_row(
            "SELECT id FROM persons WHERE guid = ?1",
            rusqlite::params![guid],
            |r| r.get::<_, i64>(0),
        )
        .unwrap();
    p.b.rename_person(b_id, "A. Lovelace").unwrap();

    p.converge();

    let a_name = person_name(&p.a, &guid).unwrap();
    let b_name = person_name(&p.b, &guid).unwrap();
    assert_eq!(a_name, b_name, "both sides must land on the same name");
    assert!(["Ada Lovelace", "A. Lovelace"].contains(&a_name.as_str()));
}

#[test]
fn a_newer_edit_beats_an_older_one_regardless_of_sync_direction() {
    let mut p = Pair::new();
    let pid = p.a.upsert_person("Ada").unwrap();
    let guid = guid_of(&p.a, "persons", pid);
    p.converge();

    let b_id = p
        .b
        .conn
        .query_row(
            "SELECT id FROM persons WHERE guid = ?1",
            rusqlite::params![guid],
            |r| r.get::<_, i64>(0),
        )
        .unwrap();

    // B edits, syncs, then A edits strictly afterwards.
    p.b.rename_person(b_id, "First").unwrap();
    p.converge();
    p.a.rename_person(pid, "Second").unwrap();
    p.converge();

    assert_eq!(person_name(&p.a, &guid).as_deref(), Some("Second"));
    assert_eq!(person_name(&p.b, &guid).as_deref(), Some("Second"));
}

#[test]
fn a_stamp_from_the_future_still_loses_to_a_later_local_edit() {
    let mut p = Pair::new();
    let pid = p.a.upsert_person("Ada").unwrap();
    let guid = guid_of(&p.a, "persons", pid);

    // Pretend A's clock is a year fast.
    let year = 365 * 24 * 60 * 60 * 1000i64;
    p.a.conn
        .execute(
            "UPDATE persons SET rev = rev + ?1 WHERE id = ?2",
            rusqlite::params![year, pid],
        )
        .unwrap();
    p.converge();

    // B's own clock is normal, but observing A's stamp must have dragged it
    // forward — otherwise B could never out-edit A again.
    let b_id = p
        .b
        .conn
        .query_row(
            "SELECT id FROM persons WHERE guid = ?1",
            rusqlite::params![guid],
            |r| r.get::<_, i64>(0),
        )
        .unwrap();
    p.b.rename_person(b_id, "Later").unwrap();
    p.converge();

    assert_eq!(person_name(&p.a, &guid).as_deref(), Some("Later"));
    assert_eq!(person_name(&p.b, &guid).as_deref(), Some("Later"));
}

// ── Deletes ─────────────────────────────────────────────────────

#[test]
fn a_delete_propagates() {
    let mut p = Pair::new();
    let cid = p.a.create_collection("Iceland", "#3584e4", None).unwrap();
    p.converge();
    assert_eq!(count(&p.b, "collections"), 1);

    p.a.delete_collection(cid).unwrap();
    p.converge();

    assert_eq!(count(&p.b, "collections"), 0);
}

#[test]
fn a_delete_does_not_come_back_on_the_next_sync() {
    let mut p = Pair::new();
    let cid = p.a.create_collection("Iceland", "#3584e4", None).unwrap();
    p.converge();
    p.a.delete_collection(cid).unwrap();
    p.converge();

    // The classic failure: B still holds the row, ships it back, and A
    // "restores" what the user deleted. The tombstone is what prevents it.
    p.converge();
    assert_eq!(count(&p.a, "collections"), 0);
    assert_eq!(count(&p.b, "collections"), 0);
}

#[test]
fn an_edit_after_a_delete_resurrects_the_row() {
    let mut p = Pair::new();
    let cid = p.a.create_collection("Iceland", "#3584e4", None).unwrap();
    let guid = guid_of(&p.a, "collections", cid);
    p.converge();

    let b_id = p
        .b
        .conn
        .query_row(
            "SELECT id FROM collections WHERE guid = ?1",
            rusqlite::params![guid],
            |r| r.get::<_, i64>(0),
        )
        .unwrap();

    // A deletes; B renames strictly afterwards, without having seen the
    // delete. The later intent wins, so the collection comes back.
    //
    // The pause is load-bearing: the clock has millisecond resolution, so two
    // operations this close together would otherwise tie and be settled by
    // the device-id tiebreak. That is correct behaviour for a genuine tie,
    // but it is not the scenario under test — without real separation this
    // asserts nothing about ordering.
    p.a.delete_collection(cid).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(2));
    p.b.rename_collection(b_id, "Iceland 2024").unwrap();

    p.converge();

    assert_eq!(collection_names(&p.a), vec!["Iceland 2024"]);
    assert_eq!(collection_names(&p.b), vec!["Iceland 2024"]);
}

#[test]
fn a_delete_after_an_edit_still_deletes() {
    let mut p = Pair::new();
    let cid = p.a.create_collection("Iceland", "#3584e4", None).unwrap();
    let guid = guid_of(&p.a, "collections", cid);
    p.converge();

    let b_id = p
        .b
        .conn
        .query_row(
            "SELECT id FROM collections WHERE guid = ?1",
            rusqlite::params![guid],
            |r| r.get::<_, i64>(0),
        )
        .unwrap();

    p.b.rename_collection(b_id, "Iceland 2024").unwrap();
    p.b_to_a();
    p.a.delete_collection(cid).unwrap();

    p.converge();

    assert_eq!(count(&p.a, "collections"), 0);
    assert_eq!(count(&p.b, "collections"), 0);
}

#[test]
fn deleting_a_collection_takes_its_memberships_with_it() {
    let mut p = Pair::new();
    let iid = add_photo(&p.a, "a.jpg", 1);
    let cid = p.a.create_collection("Iceland", "#3584e4", None).unwrap();
    p.a.add_image_to_collection(cid, iid).unwrap();
    p.converge();
    assert_eq!(count(&p.b, "collection_images"), 1);

    p.a.delete_collection(cid).unwrap();
    p.converge();

    // Only the parent is tombstoned; B's own cascade clears its children.
    assert_eq!(count(&p.b, "collection_images"), 0);
}

// ── Image identity ──────────────────────────────────────────────

#[test]
fn the_same_photo_imported_on_both_devices_becomes_one_row() {
    let mut p = Pair::new();
    // Same bytes, imported independently — so two different guids.
    add_photo(&p.a, "IMG_1234.jpg", 7);
    add_photo(&p.b, "IMG_1234.jpg", 7);

    p.converge();

    assert_eq!(count(&p.a, "images"), 1, "A grew a duplicate");
    assert_eq!(count(&p.b, "images"), 1, "B grew a duplicate");
    let a_guid: String = p
        .a
        .conn
        .query_row("SELECT guid FROM images", [], |r| r.get(0))
        .unwrap();
    let b_guid: String = p
        .b
        .conn
        .query_row("SELECT guid FROM images", [], |r| r.get(0))
        .unwrap();
    assert_eq!(a_guid, b_guid, "the two sides must agree on one identity");
}

#[test]
fn different_photos_are_not_unified() {
    let mut p = Pair::new();
    add_photo(&p.a, "a.jpg", 1);
    add_photo(&p.b, "b.jpg", 2);

    p.converge();

    assert_eq!(count(&p.a, "images"), 2);
    assert_eq!(count(&p.b, "images"), 2);
}

// ── Local-only state ────────────────────────────────────────────

#[test]
fn a_file_missing_on_one_device_stays_present_on_the_other() {
    let mut p = Pair::new();
    let path = PathBuf::from("/photos/a.jpg");
    p.a.insert_image(&path, &hash(1), 1024).unwrap();
    p.converge();

    // B's copy of the file goes away. That is a fact about B's disk.
    p.b.mark_missing(&PathBuf::from("/photos/a.jpg")).ok();
    p.converge();

    let a_status: String = p
        .a
        .conn
        .query_row("SELECT status FROM images", [], |r| r.get(0))
        .unwrap();
    assert_eq!(
        a_status, "present",
        "B's local disk state must not blank A's library"
    );
}

fn holding_states(db: &Database) -> Vec<(String, String)> {
    let mut stmt = db
        .conn
        .prepare("SELECT device_id, state FROM image_holdings ORDER BY device_id")
        .unwrap();
    let rows = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    rows
}

/// The fact a peer *can* use: not "missing" (that is B's disk), but "the
/// device that held this file no longer does".
#[test]
fn a_lost_file_is_reported_to_the_other_device() {
    let mut p = Pair::new();
    let path = PathBuf::from("/photos/a.jpg");
    p.a.insert_image(&path, &hash(1), 1024).unwrap();
    p.a.publish_holdings().unwrap();
    p.converge();
    let a_dev = p.a.device_id().to_owned();
    assert_eq!(holding_states(&p.b), [(a_dev.clone(), "present".into())]);

    p.a.mark_missing(&path).unwrap();
    p.a.publish_holdings().unwrap();
    p.converge();
    assert_eq!(holding_states(&p.b), [(a_dev.clone(), "missing".into())]);

    // B holds no copy, so it publishes nothing of its own about this photo.
    p.b.publish_holdings().unwrap();
    assert_eq!(holding_states(&p.b).len(), 1);

    p.a.mark_present(&path).unwrap();
    p.a.publish_holdings().unwrap();
    p.converge();
    assert_eq!(holding_states(&p.b), [(a_dev, "present".into())]);
}

/// Asking for a file nobody holds cannot succeed, so a lost photo leaves the
/// transfer queues, and comes back the moment its holder finds it again.
#[test]
fn a_lost_photo_is_not_requested() {
    let mut p = Pair::new();
    let path = PathBuf::from("/photos/a.jpg");
    p.a.insert_image(&path, &hash(1), 1024).unwrap();
    p.a.insert_image(&PathBuf::from("/photos/unknown.jpg"), &hash(2), 1024).unwrap();
    // Only the first photo's holding is published; the second stands in for a
    // row replicated by a build that predates holdings.
    p.a.publish_holdings().unwrap();
    p.a.conn
        .execute("DELETE FROM image_holdings WHERE image_id = (SELECT id FROM images WHERE hash = ?1)",
                 [hash(2).as_slice()])
        .unwrap();
    p.converge();
    let queued = |db: &Database| {
        (db.originals_to_fetch(10).unwrap().len(), db.wanted_hashes(10).unwrap().len(),
         db.remote_original_counts().unwrap().iter().map(|(_, n)| *n).sum::<i64>())
    };
    assert_eq!(queued(&p.b), (2, 2, 2));

    p.a.mark_missing(&path).unwrap();
    p.a.publish_holdings().unwrap();
    p.converge();
    assert_eq!(queued(&p.b), (1, 1, 1), "only the photo nobody reported on is still asked for");

    p.a.mark_present(&path).unwrap();
    p.a.publish_holdings().unwrap();
    p.converge();
    assert_eq!(queued(&p.b), (2, 2, 2));
}

/// A raw hash is a content fact: an edit made where the hash was not yet
/// known must not erase it, whichever way the two sides sync first.
#[test]
fn a_raw_hash_survives_a_newer_edit_that_lacked_it() {
    for a_first in [true, false] {
        let mut p = Pair::new();
        let jpg = PathBuf::from("/photos/a.jpg");
        let raf = PathBuf::from("/photos/a.raf");
        p.a.insert_image_with_raw(&jpg, &hash(1), 10, Some(&raf)).unwrap();
        p.converge();

        let a_id = p.a.image_id_for_path(&jpg).unwrap().unwrap();
        p.a.record_raw_hashes(&[(a_id, raf.clone(), [5; 32])]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));
        // B edits the photo without having heard of the hash.
        let b_id: i64 = p.b.conn.query_row("SELECT id FROM images", [], |r| r.get(0)).unwrap();
        let stack = p.b.create_stack().unwrap();
        p.b.set_image_stack(b_id, Some(stack)).unwrap();

        if a_first {
            p.a_to_b();
        } else {
            p.b_to_a();
        }
        p.converge();

        assert_eq!(p.a.raw_hash_of(a_id).unwrap(), Some([5; 32]), "a_first = {a_first}");
        assert_eq!(p.b.raw_hash_of(b_id).unwrap(), Some([5; 32]), "a_first = {a_first}");
        assert_eq!(projection(&p.a), projection(&p.b));
    }
}

/// Two devices holding the same photo each say so, and one losing its copy
/// cannot hide the other's.
#[test]
fn each_device_reports_its_own_copy_of_a_shared_photo() {
    let mut p = Pair::new();
    p.a.insert_image(&PathBuf::from("/a/x.jpg"), &hash(7), 1024).unwrap();
    p.b.insert_image(&PathBuf::from("/b/x.jpg"), &hash(7), 1024).unwrap();
    p.a.publish_holdings().unwrap();
    p.b.publish_holdings().unwrap();
    p.converge();
    assert_eq!(count(&p.a, "images"), 1, "the same bytes unify");

    p.b.mark_missing(&PathBuf::from("/b/x.jpg")).unwrap();
    p.b.publish_holdings().unwrap();
    p.converge();

    let (a_dev, b_dev) = (p.a.device_id().to_owned(), p.b.device_id().to_owned());
    let mut expected = vec![(a_dev, "present".to_owned()), (b_dev, "missing".to_owned())];
    expected.sort();
    assert_eq!(holding_states(&p.a), expected);
    assert_eq!(holding_states(&p.b), expected);
}

/// §3.5: a photo that arrives from a peer is a real library entry whose bytes
/// happen to be elsewhere.
#[test]
fn an_arriving_photo_lands_present_and_remote() {
    let mut p = Pair::new();
    add_photo(&p.a, "a.jpg", 1);

    let batch = p.a.collect_changes(0, DEFAULT_MAX_REVS).unwrap();
    p.b.apply_batch_from(&batch, Some(p.a.device_id())).unwrap();
    p.b_seen = batch.next_rev;

    let (status, locality, origin): (String, String, Option<String>) = p
        .b
        .conn
        .query_row("SELECT status, locality, origin_device FROM images", [], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .unwrap();

    // `present` is what puts it in the grid — before V20 this landed
    // `missing`, which hid every relayed photo.
    assert_eq!(status, "present");
    assert_eq!(locality, "remote");
    assert_eq!(origin.as_deref(), Some(p.a.device_id()));
}

/// The other half: if this device already holds the file, the row it merges
/// into keeps pointing at the local copy. Otherwise a servant in *full* mode
/// would be told its own photos live somewhere else.
#[test]
fn a_photo_this_device_already_holds_stays_local() {
    let mut p = Pair::new();
    add_photo(&p.a, "a.jpg", 1);
    // Same content hash, different path — the identity-reconciliation case.
    p.b.insert_image(&PathBuf::from("/laptop/a.jpg"), &hash(1), 1024)
        .unwrap();

    let batch = p.a.collect_changes(0, DEFAULT_MAX_REVS).unwrap();
    let report = p.b.apply_batch_from(&batch, Some(p.a.device_id())).unwrap();
    p.b_seen = batch.next_rev;
    assert_eq!(report.unified, 1, "the two rows are the same photo");

    let (locality, origin, count): (String, Option<String>, i64) = p
        .b
        .conn
        .query_row(
            "SELECT locality, origin_device, (SELECT COUNT(*) FROM images) FROM images",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .unwrap();
    assert_eq!(count, 1, "no duplicate row");
    assert_eq!(locality, "local", "the file really is on this disk");
    assert_eq!(origin, None);
}

/// `locality` is machine-local, so it must not ride back to the peer and must
/// not be flattened by a later update from it.
#[test]
fn locality_does_not_replicate() {
    let mut p = Pair::new();
    let a_id = add_photo(&p.a, "a.jpg", 1);

    let batch = p.a.collect_changes(0, DEFAULT_MAX_REVS).unwrap();
    p.b.apply_batch_from(&batch, Some(p.a.device_id())).unwrap();
    p.b_seen = batch.next_rev;

    // A later edit on A updates B's row without touching where its bytes live.
    p.a.update_image_hash_and_orientation(a_id, &hash(9), 6).unwrap();
    p.converge();

    let b_locality: String = p
        .b
        .conn
        .query_row("SELECT locality FROM images", [], |r| r.get(0))
        .unwrap();
    assert_eq!(b_locality, "remote");

    // And A never learned about B's copy at all.
    let a_locality: String = p
        .a
        .conn
        .query_row("SELECT locality FROM images", [], |r| r.get(0))
        .unwrap();
    assert_eq!(a_locality, "local");
}

#[test]
fn a_local_path_is_never_overwritten_by_a_peers_path() {
    let mut p = Pair::new();
    let path = PathBuf::from("/workstation/photos/a.jpg");
    p.a.insert_image(&path, &hash(1), 1024).unwrap();
    p.converge();
    p.b.conn
        .execute(
            "UPDATE images SET path = '/laptop/pics/a.jpg', status = 'present'",
            [],
        )
        .unwrap();

    // Another round of edits from A must not relocate B's copy.
    let a_id = p.a.image_id_for_path(&path).unwrap().unwrap();
    p.a.update_image_hash_and_orientation(a_id, &hash(9), 6).unwrap();
    p.converge();

    let b_path: String = p
        .b
        .conn
        .query_row("SELECT path FROM images", [], |r| r.get(0))
        .unwrap();
    assert_eq!(b_path, "/laptop/pics/a.jpg");
    // ...while the replicated columns did travel.
    let b_orientation: i64 = p
        .b
        .conn
        .query_row("SELECT orientation FROM images", [], |r| r.get(0))
        .unwrap();
    assert_eq!(b_orientation, 6);
}

// ── Relationships ───────────────────────────────────────────────

#[test]
fn faces_and_their_person_links_replicate() {
    let mut p = Pair::new();
    let iid = add_photo(&p.a, "a.jpg", 1);
    let fid = p
        .a
        .insert_face_detection(iid, [0.1, 0.2, 0.3, 0.4], &[0.5f32; 512], 0.93)
        .unwrap();
    let pid = p.a.upsert_person("Ada").unwrap();
    p.a.assign_face_to_person(fid, Some(pid)).unwrap();

    p.converge();

    // The embedding rides along so the laptop needs no ONNX models, and the
    // face keeps its name because the link travels as a guid.
    let (name, conf, bbox_x1, emb_len): (String, f64, f64, i64) = p
        .b
        .conn
        .query_row(
            "SELECT p.name, f.confidence, f.bbox_x1, LENGTH(f.embedding)
             FROM face_detections f JOIN persons p ON p.id = f.person_id",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        )
        .unwrap();
    assert_eq!(name, "Ada");
    assert!((conf - 0.93).abs() < 1e-6);
    assert!((bbox_x1 - 0.1).abs() < 1e-6);
    assert_eq!(emb_len, 512 * 4, "512 f32s should survive intact");
}

#[test]
fn a_membership_arriving_before_its_collection_is_retried_not_dropped() {
    let p = Pair::new();
    let iid = add_photo(&p.a, "a.jpg", 1);
    let cid = p.a.create_collection("Iceland", "#3584e4", None).unwrap();
    p.a.add_image_to_collection(cid, iid).unwrap();

    // Deliver *only* the membership row, with its parents held back.
    let full = p.a.collect_changes(0, DEFAULT_MAX_REVS).unwrap();
    let orphan = SyncBatch {
        rows: full
            .rows
            .iter()
            .filter(|r| r.entity() == Entity::CollectionImage)
            .cloned()
            .collect(),
        tombstones: vec![],
        aliases: vec![],
        next_rev: full.next_rev,
    };
    let report = p.b.apply_batch(&orphan).unwrap();
    assert_eq!(report.deferred, 1);
    assert_eq!(count(&p.b, "collection_images"), 0);

    // The real batch carries the parents too, and the row lands.
    p.b.apply_batch(&full).unwrap();
    assert_eq!(count(&p.b, "collection_images"), 1);
}

#[test]
fn a_stack_and_its_members_replicate_despite_the_reference_cycle() {
    let mut p = Pair::new();
    let one = add_photo(&p.a, "a.jpg", 1);
    let two = add_photo(&p.a, "b.jpg", 2);
    let stack = p.a.create_stack().unwrap();
    p.a.set_image_stack(one, Some(stack)).unwrap();
    p.a.set_image_stack(two, Some(stack)).unwrap();
    p.a.set_stack_cover(stack, two).unwrap();

    p.converge();

    // images.stack_id → stacks.cover_image_id → images is a cycle no single
    // insertion order can satisfy; pass 4 is what resolves it.
    let members: i64 = p
        .b
        .conn
        .query_row(
            "SELECT COUNT(*) FROM images WHERE stack_id IS NOT NULL",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(members, 2);

    let cover_hash: Vec<u8> = p
        .b
        .conn
        .query_row(
            "SELECT i.hash FROM stacks s JOIN images i ON i.id = s.cover_image_id",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(cover_hash, hash(2).to_vec(), "the chosen cover must survive");
}

#[test]
fn nested_collections_keep_their_parent() {
    let mut p = Pair::new();
    let parent = p.a.create_collection("Travel", "#3584e4", None).unwrap();
    p.a.create_collection("Iceland", "#e44", Some(parent)).unwrap();

    p.converge();

    let (child, parent_name): (String, String) = p
        .b
        .conn
        .query_row(
            "SELECT c.name, pa.name FROM collections c
             JOIN collections pa ON pa.id = c.parent_id",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    assert_eq!(child, "Iceland");
    assert_eq!(parent_name, "Travel");
}

// ── Batching ────────────────────────────────────────────────────

#[test]
fn a_batch_never_splits_a_stamp_group() {
    let db = Database::open(&tempfile::tempdir().unwrap().path().join("l.db")).unwrap();
    // `tombstone` stamps every id in one call with a single rev, so this
    // group is indivisible.
    let ids: Vec<i64> = (0..50)
        .map(|i| {
            let c = db
                .create_collection(&format!("c{i}"), "#fff", None)
                .unwrap();
            c
        })
        .collect();
    db.delete_synced("collections", &ids).unwrap();

    // Ask for a single stamp's worth of changes, starting just below the
    // tombstone group.
    let before = db
        .conn
        .query_row("SELECT MIN(rev) - 1 FROM sync_tombstones", [], |r| {
            r.get::<_, i64>(0)
        })
        .unwrap();
    let batch = db.collect_changes(before, 1).unwrap();

    // All 50 must arrive together: acknowledging a watermark that sits inside
    // the group would silently lose the rest forever.
    assert_eq!(batch.tombstones.len(), 50);
}

#[test]
fn paging_through_many_batches_loses_nothing() {
    let p = Pair::new();
    for i in 0..40 {
        p.a.create_collection(&format!("c{i:02}"), "#fff", None).unwrap();
    }

    // Deliberately tiny batches to force many round trips.
    let mut seen = 0i64;
    loop {
        let batch = p.a.collect_changes(seen, 3).unwrap();
        if batch.is_empty() && batch.next_rev == seen {
            break;
        }
        p.b.apply_batch(&batch).unwrap();
        seen = batch.next_rev;
    }

    assert_eq!(count(&p.b, "collections"), 40);
}

#[test]
fn a_watermark_only_advances_over_delivered_changes() {
    let p = Pair::new();
    p.a.create_collection("Iceland", "#3584e4", None).unwrap();
    let first = p.a.collect_changes(0, DEFAULT_MAX_REVS).unwrap();
    assert!(first.next_rev > 0);

    // Nothing new since — the watermark must hold, not creep forward.
    let second = p.a.collect_changes(first.next_rev, DEFAULT_MAX_REVS).unwrap();
    assert!(second.is_empty());
    assert_eq!(second.next_rev, first.next_rev);
}

// ── Derived data ────────────────────────────────────────────────

#[test]
fn apply_reports_which_derived_values_need_recomputing() {
    let p = Pair::new();
    let iid = add_photo(&p.a, "a.jpg", 1);
    let cid = p.a.create_collection("Iceland", "#3584e4", None).unwrap();
    p.a.add_image_to_collection(cid, iid).unwrap();
    let fid = p
        .a
        .insert_face_detection(iid, [0.1, 0.2, 0.3, 0.4], &[0.5f32; 512], 0.9)
        .unwrap();
    let pid = p.a.upsert_person("Ada").unwrap();
    p.a.assign_face_to_person(fid, Some(pid)).unwrap();

    let batch = p.a.collect_changes(0, DEFAULT_MAX_REVS).unwrap();
    let report = p.b.apply_batch(&batch).unwrap();

    // Centroids and representative ids are local rowids and never replicate,
    // so the caller has to refresh them for exactly these rows.
    assert_eq!(report.touched_collections.len(), 1);
    assert_eq!(report.touched_persons.len(), 1);
}

#[test]
fn derived_tables_are_not_replicated() {
    let mut p = Pair::new();
    let iid = add_photo(&p.a, "a.jpg", 1);
    p.a.insert_image_hash(iid, "onnx:test", &[0u8; 16]).unwrap();
    p.a.replace_exif_tags(iid, &[("Make".into(), "Fujifilm".into())])
        .unwrap();

    p.converge();

    // Both are cheap to recompute and are namespaced by model settings that
    // may differ between the two machines.
    assert_eq!(count(&p.b, "image_hashes"), 0);
    assert_eq!(count(&p.b, "image_exif_tags"), 0);
    assert_eq!(count(&p.b, "images"), 1);
}

// ── Wire-level guards ───────────────────────────────────────────

#[test]
fn a_tombstone_names_a_replicated_entity() {
    let db = Database::open(&tempfile::tempdir().unwrap().path().join("l.db")).unwrap();
    let cid = db.create_collection("Iceland", "#3584e4", None).unwrap();
    db.delete_collection(cid).unwrap();

    let batch = db.collect_changes(0, DEFAULT_MAX_REVS).unwrap();
    assert_eq!(batch.tombstones.len(), 1);
    assert_eq!(batch.tombstones[0].entity, Entity::Collection);
    assert!(batch.tombstones[0].stamp > Stamp::new(0, String::new()));
}

// ── Randomised convergence ──────────────────────────────────────

/// Deterministic xorshift — a fixed seed makes any failure reproducible,
/// which a real RNG would not.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// The complete replicated state, in a canonical order.
///
/// Reuses `collect_changes` from stamp zero: it already projects exactly the
/// columns that replicate and rewrites foreign keys as guids, so it *is* the
/// definition of "what both devices are supposed to agree on". Anything
/// machine-local — rowids, paths, `status` — is absent by construction.
fn projection(db: &Database) -> String {
    let mut batch = db.collect_changes(0, MAX_REVS_LIMIT).unwrap();

    // `origin_path` and `file_size` ride along on the wire so a receiver can
    // name a photo it has never seen and estimate a transfer, but they are
    // *advisory*: each device keeps its own copy's location, and converged
    // libraries are expected to disagree about them. Comparing them would
    // assert the opposite of the design.
    for row in &mut batch.rows {
        if let crate::sync::SyncRow::Image(img) = row {
            img.origin_path = String::new();
            img.file_size = 0;
        }
    }

    batch.rows.sort_by(|a, b| a.guid().cmp(b.guid()));
    batch.tombstones.sort_by(|a, b| a.guid.cmp(&b.guid));
    batch.aliases.sort_by(|a, b| a.alias.cmp(&b.alias));
    serde_json::to_string_pretty(&(&batch.rows, &batch.tombstones, &batch.aliases)).unwrap()
}

/// Apply one arbitrary user action to `db`, chosen by `rng`.
fn random_edit(db: &Database, rng: &mut Rng, tag: &str) {
    /// Pick a row deterministically.
    ///
    /// `ORDER BY RANDOM()` would make the whole test unreproducible: a seed
    /// that fails could never be re-run to find out *why*, and a fix could
    /// not be told apart from a lucky run.
    fn pick(db: &Database, table: &str, rng: &mut Rng) -> Option<i64> {
        let mut stmt = db
            .conn
            .prepare(&format!("SELECT id FROM {table} ORDER BY id"))
            .ok()?;
        let ids: Vec<i64> = stmt
            .query_map([], |r| r.get::<_, i64>(0))
            .ok()?
            .filter_map(|r| r.ok())
            .collect();
        if ids.is_empty() {
            return None;
        }
        Some(ids[rng.below(ids.len() as u64) as usize])
    }

    match rng.below(10) {
        0 | 1 => {
            let n = rng.next() % 1000;
            let path = PathBuf::from(format!("/{tag}/img{n}.jpg"));
            let _ = db.insert_image(&path, &hash((n % 251) as u8), 1024);
        }
        2 => {
            let n = rng.next() % 20;
            let _ = db.create_collection(&format!("coll{n}"), "#3584e4", None);
        }
        3 => {
            if let Some(id) = pick(db, "collections", rng) {
                let _ = db.rename_collection(id, &format!("renamed-{tag}-{}", rng.next() % 100));
            }
        }
        4 => {
            if let Some(id) = pick(db, "collections", rng) {
                let _ = db.delete_collection(id);
            }
        }
        5 => {
            let c = pick(db, "collections", rng);
            let i = pick(db, "images", rng);
            if let (Some(c), Some(i)) = (c, i) {
                let _ = db.add_image_to_collection(c, i);
            }
        }
        6 => {
            let c = pick(db, "collections", rng);
            let i = pick(db, "images", rng);
            if let (Some(c), Some(i)) = (c, i) {
                let _ = db.remove_image_from_collection(c, i);
            }
        }
        7 => {
            let n = rng.next() % 8;
            let _ = db.upsert_person(&format!("person{n}"));
        }
        8 => {
            if let Some(id) = pick(db, "images", rng) {
                let _ = db.insert_face_detection(id, [0.1, 0.1, 0.5, 0.5], &[0.25f32; 512], 0.9);
            }
        }
        _ => {
            let f = pick(db, "face_detections", rng);
            let p = pick(db, "persons", rng);
            if let (Some(f), Some(p)) = (f, p) {
                let _ = db.assign_face_to_person(f, Some(p));
            }
        }
    }

    // A file this device holds comes and goes. Holdings are published the
    // way the scanner publishes them: in a sweep after the status change.
    if rng.below(3) == 0 {
        if let Some(id) = pick(db, "images", rng) {
            let row: Option<(String, String, String)> = db
                .conn
                .query_row(
                    "SELECT path, status, locality FROM images WHERE id = ?1",
                    [id],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .ok();
            if let Some((path, status, locality)) = row {
                if locality == "local" {
                    let path = PathBuf::from(path);
                    let _ = if status == "present" {
                        db.mark_missing(&path)
                    } else {
                        db.mark_present(&path)
                    };
                }
            }
        }
        db.publish_holdings().unwrap();
    }
}

#[test]
fn random_concurrent_edits_always_converge() {
    for seed in 1..=60u64 {
        let mut p = Pair::new();
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));

        for round in 0..12 {
            // Both sides edit while disconnected...
            for _ in 0..rng.below(5) + 1 {
                random_edit(&p.a, &mut rng, "a");
            }
            for _ in 0..rng.below(5) + 1 {
                random_edit(&p.b, &mut rng, "b");
            }
            // ...and only sometimes reconnect, so divergence accumulates.
            if round % 3 != 2 {
                p.converge();
            }
        }
        p.converge();

        let a = projection(&p.a);
        let b = projection(&p.b);
        assert_eq!(a, b, "seed {seed}: the two libraries did not converge");
    }
}

#[test]
fn convergence_survives_tiny_batches() {
    let mut p = Pair::new();
    let mut rng = Rng(0xDEAD_BEEF);
    for _ in 0..40 {
        random_edit(&p.a, &mut rng, "a");
        random_edit(&p.b, &mut rng, "b");
    }

    // One stamp per batch — the most adversarial paging possible.
    for _ in 0..400 {
        let fwd = p.a.collect_changes(p.b_seen, 1).unwrap();
        p.b.apply_batch(&fwd).unwrap();
        p.b_seen = fwd.next_rev;

        let back = p.b.collect_changes(p.a_seen, 1).unwrap();
        p.a.apply_batch(&back).unwrap();
        p.a_seen = back.next_rev;

        if fwd.is_empty() && back.is_empty() {
            break;
        }
    }

    assert_eq!(projection(&p.a), projection(&p.b));
}

#[test]
fn an_unreadable_change_blocks_the_window_until_repaired() {
    let mut p = Pair::new();
    let first = add_photo(&p.a, "a.jpg", 1);
    add_photo(&p.a, "b.jpg", 2);
    p.a.conn.execute("UPDATE images SET hash = x'01' WHERE id = ?1", [first]).unwrap();
    assert!(p.a.collect_changes(0, 100).is_err());
    p.a.conn.execute("UPDATE images SET hash = ?1 WHERE id = ?2",
                     rusqlite::params![hash(1).as_slice(), first]).unwrap();
    p.a_to_b();
    assert_eq!(count(&p.b, "images"), 2);

    p.b.conn.execute("UPDATE images SET hash = x'00'", []).unwrap();
    assert!(p.b.wanted_hashes(10).is_err());
    assert!(p.b.originals_to_fetch(10).is_err());
}

#[test]
fn bad_tombstones_and_aliases_cannot_be_acknowledged() {
    let p = Pair::new();
    p.a.conn.execute_batch(
        "INSERT INTO sync_tombstones(guid, entity, rev, rev_dev) VALUES ('gone','unknown',1,'a');
         INSERT INTO sync_guid_aliases(alias, guid, rev, rev_dev) VALUES ('old','new',2,x'01');",
    ).unwrap();
    assert!(p.a.collect_changes(0, 1).is_err());
    assert!(p.a.collect_changes(1, 1).is_err());
    p.a.conn.execute_batch(
        "UPDATE sync_tombstones SET entity = 'images';
         UPDATE sync_guid_aliases SET rev_dev = 'a';",
    ).unwrap();
    let batch = p.a.collect_changes(0, 2).unwrap();
    assert_eq!((batch.tombstones.len(), batch.aliases.len(), batch.next_rev), (1, 1, 2));
}

#[test]
fn replay_cannot_replace_a_newer_face_assignment() {
    let p = Pair::new();
    let image = add_photo(&p.a, "a.jpg", 1);
    let face = p.a.insert_face_detection(image, [0.1, 0.2, 0.3, 0.4], &[0.5; 512], 0.9).unwrap();
    let ada = p.a.upsert_person("Ada").unwrap();
    p.a.assign_face_to_person(face, Some(ada)).unwrap();
    let old = p.a.collect_changes(0, 100).unwrap();
    p.b.apply_batch(&old).unwrap();
    let local_face: i64 = p.b.conn.query_row("SELECT id FROM face_detections", [], |r| r.get(0)).unwrap();
    let grace = p.b.upsert_person("Grace").unwrap();
    p.b.assign_face_to_person(local_face, Some(grace)).unwrap();
    let report = p.b.apply_batch(&old).unwrap();
    let assigned: i64 = p.b.conn.query_row("SELECT person_id FROM face_detections", [], |r| r.get(0)).unwrap();
    assert_eq!(assigned, grace);
    assert!(report.touched_persons.is_empty());
}

#[test]
fn one_revision_pages_keep_nullable_references_even_when_targets_are_newer() {
    let p = Pair::new();
    let image = add_photo(&p.a, "a.jpg", 1);
    let stack = p.a.create_stack().unwrap();
    p.a.set_image_stack(image, Some(stack)).unwrap();
    p.a.set_stack_cover(stack, image).unwrap();
    let face = p.a.insert_face_detection(image, [0.1, 0.2, 0.3, 0.4], &[0.5; 512], 0.9).unwrap();
    let ada = p.a.upsert_person("Ada").unwrap();
    p.a.assign_face_to_person(face, Some(ada)).unwrap();
    p.a.rename_person(ada, "Ada Lovelace").unwrap();
    let parent = p.a.create_collection("Places", "#fff", None).unwrap();
    p.a.create_collection("Iceland", "#fff", Some(parent)).unwrap();
    p.a.rename_collection(parent, "Travel").unwrap();

    let mut since = 0;
    loop {
        let batch = p.a.collect_changes(since, 1).unwrap();
        if batch.is_empty() { break; }
        assert!(batch.next_rev > since);
        assert_eq!(p.b.apply_batch(&batch).unwrap().deferred, 0);
        since = batch.next_rev;
    }
    for sql in [
        "SELECT COUNT(*) FROM images i JOIN stacks s ON i.stack_id=s.id AND s.cover_image_id=i.id",
        "SELECT COUNT(*) FROM face_detections f JOIN persons p ON f.person_id=p.id WHERE p.name='Ada Lovelace'",
        "SELECT COUNT(*) FROM collections c JOIN collections p ON c.parent_id=p.id WHERE p.name='Travel'",
    ] {
        assert_eq!(p.b.conn.query_row(sql, [], |r| r.get::<_, i64>(0)).unwrap(), 1, "{sql}");
    }
}

#[test]
fn alias_chains_preserve_the_winner_and_its_delete_across_replay() {
    use super::{GuidAlias, Tombstone};
    let p = Pair::new();
    add_photo(&p.a, "a.jpg", 1);
    let original = p.a.collect_changes(0, 100).unwrap();
    let lost = original.rows[0].guid();
    let rev = original.next_rev;
    let aliases = SyncBatch {
        aliases: vec![
            GuidAlias { alias: "middle".into(), guid: "winner".into(), stamp: Stamp::new(rev + 1, "b") },
            GuidAlias { alias: lost.into(), guid: "middle".into(), stamp: Stamp::new(rev + 2, "b") },
        ],
        ..Default::default()
    };
    p.b.apply_batch(&aliases).unwrap();
    p.b.apply_batch(&original).unwrap();
    let guid: String = p.b.conn.query_row("SELECT guid FROM images", [], |r| r.get(0)).unwrap();
    assert_eq!(guid, "winner");
    let delete = SyncBatch {
        tombstones: vec![Tombstone {
            guid: lost.into(),
            entity: Entity::Image,
            stamp: Stamp::new(rev + 3, "b"),
        }],
        ..Default::default()
    };
    p.b.apply_batch(&delete).unwrap();
    assert_eq!(p.b.apply_batch(&original).unwrap().stale, 1);
    assert_eq!(count(&p.b, "images"), 0);
    let batch = p.b.collect_changes(0, 100).unwrap();
    assert_eq!(batch.tombstones[0].guid, "winner");
}

#[test]
fn cyclic_aliases_roll_back_the_batch() {
    use super::GuidAlias;
    let p = Pair::new();
    let batch = SyncBatch {
        aliases: [("a", "b"), ("b", "a")].into_iter().map(|(from, to)| GuidAlias {
            alias: from.into(), guid: to.into(), stamp: Stamp::new(1, "b"),
        }).collect(),
        ..Default::default()
    };
    assert!(p.b.apply_batch(&batch).is_err());
    assert_eq!(count(&p.b, "sync_guid_aliases"), 0);
}

#[test]
fn image_cascade_invalidates_person_even_if_face_tombstone_arrives_last() {
    let p = Pair::new();
    let image = add_photo(&p.a, "a.jpg", 1);
    let face = p.a.insert_face_detection(image, [0.1, 0.2, 0.3, 0.4], &[0.5; 512], 0.9).unwrap();
    let person = p.a.upsert_person("Ada").unwrap();
    p.a.assign_face_to_person(face, Some(person)).unwrap();
    let initial = p.a.collect_changes(0, 100).unwrap();
    p.b.apply_batch(&initial).unwrap();
    p.a.delete_synced("images", &[image]).unwrap();
    let mut deletion = p.a.collect_changes(initial.next_rev, 100).unwrap();
    deletion.tombstones.sort_by_key(|t| t.entity != Entity::Image);
    let report = p.b.apply_batch(&deletion).unwrap();
    let local_person: i64 = p.b.conn.query_row("SELECT id FROM persons", [], |r| r.get(0)).unwrap();
    assert_eq!(report.touched_persons, vec![local_person]);
    assert_eq!(count(&p.b, "face_detections"), 0);
}

#[test]
fn membership_upsert_refreshes_its_actual_collection() {
    let mut p = Pair::new();
    let image = add_photo(&p.a, "a.jpg", 1);
    let collection = p.a.create_collection("People", "#fff", None).unwrap();
    p.a_to_b();
    let b_image: i64 = p.b.conn.query_row("SELECT id FROM images", [], |r| r.get(0)).unwrap();
    let b_collection: i64 = p.b.conn.query_row("SELECT id FROM collections", [], |r| r.get(0)).unwrap();
    p.b.add_image_to_collection(b_collection, b_image).unwrap();
    p.b.create_collection("Other", "#fff", None).unwrap();
    p.a.observe_remote_rev(p.b.stamp().unwrap().0);
    p.a.add_image_to_collection(collection, image).unwrap();
    let report = p.a_to_b();
    assert_eq!(report.touched_collections, vec![b_collection]);
    assert_eq!(count(&p.b, "collection_images"), 1);
}

#[test]
fn independent_unique_rows_keep_the_newer_edit_in_both_directions() {
    let mut p = Pair::new();
    let image = add_photo(&p.a, "a.jpg", 1);
    p.a_to_b();
    let b_image: i64 = p.b.conn.query_row("SELECT id FROM images", [], |r| r.get(0)).unwrap();
    let trip = p.a.create_collection("Trip", "old", None).unwrap();
    p.a.add_image_to_collection(trip, image).unwrap();
    p.a.upsert_person("Ada").unwrap();
    p.a.insert_ai_description(image, "test", "old").unwrap();
    let old = p.a.collect_changes(p.b_seen, 100).unwrap();
    p.b.observe_remote_rev(old.next_rev);
    let newer = p.b.create_collection("Trip", "new", None).unwrap();
    p.b.add_image_to_collection(newer, b_image).unwrap();
    p.b.upsert_person("Ada").unwrap();
    p.b.insert_ai_description(b_image, "test", "new").unwrap();
    let expected = p.b.collect_changes(0, 100).unwrap();
    let report = p.b.apply_batch(&old).unwrap();
    assert!(!report.changed());
    assert_eq!(p.b.collect_changes(0, 100).unwrap(), expected);
    p.a.apply_batch(&expected).unwrap();
    assert_eq!(p.a.ai_description_for_image(image, "test").unwrap().as_deref(), Some("new"));
    assert_eq!(p.a.collection_by_id(trip).unwrap().unwrap().color, "new");
    assert_eq!(count(&p.a, "collection_images"), 1);
    assert_eq!(p.a.apply_batch(&old).unwrap().updated, 0);
}

#[test]
fn alias_arrival_never_beats_a_newer_delete_or_revives_an_old_version() {
    use super::{GuidAlias, Tombstone};
    for (delete_first, retire_before_delete) in [(true, true), (true, false), (false, false)] {
        let p = Pair::new();
        add_photo(&p.a, "a.jpg", 1);
        let original = p.a.collect_changes(0, 100).unwrap();
        p.b.apply_batch(&original).unwrap();
        let old = original.rows[0].guid().to_owned();
        let alias = SyncBatch {
            aliases: vec![GuidAlias {
                alias: old.clone(),
                guid: "winner".into(),
                stamp: Stamp::new(original.next_rev + 1, "peer"),
            }],
            ..Default::default()
        };
        let delete = SyncBatch {
            tombstones: vec![Tombstone {
                entity: Entity::Image,
                guid: if retire_before_delete { old } else { "winner".into() },
                stamp: Stamp::new(original.next_rev + 2, "peer"),
            }],
            ..Default::default()
        };
        if delete_first {
            p.b.apply_batch(&delete).unwrap();
            p.b.apply_batch(&alias).unwrap();
        } else {
            p.b.apply_batch(&alias).unwrap();
            p.b.apply_batch(&delete).unwrap();
        }
        p.b.apply_batch(&original).unwrap();
        assert_eq!(count(&p.b, "images"), 0);
        let sent = p.b.collect_changes(0, 100).unwrap();
        assert_eq!(sent.tombstones.len(), 1);
        assert_eq!(sent.tombstones[0].guid, "winner");
    }
}
