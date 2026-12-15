//! Copy a selection, register landed display files, and commit group decisions.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::session::{CopyOutcome, CopyPlan, PhotoId};

use maple_db::lock_db;

/// A changed destination or naming scheme starts a separate copy.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct CopyTarget {
    pub source: PathBuf,
    pub library: PathBuf,
    pub root: PathBuf,
    pub folder: String,
    pub filename: String,
}

pub struct CopyReport {
    pub summary: maple_import::CopySummary,
    pub errors: HashSet<PathBuf>,
    pub registered: usize,
    pub outcomes: HashMap<PhotoId, CopyOutcome>,
}

impl CopyTarget {
    /// Run on the copy worker. Keep file publication, receipt updates, and
    /// registration together even when the import window has been closed.
    pub fn execute(
        &self,
        db: &Arc<Mutex<maple_db::Database>>,
        mut plan: CopyPlan,
        algorithm_key: &str,
        cancel: &AtomicBool,
        progress: impl FnMut(usize, usize),
    ) -> anyhow::Result<CopyReport> {
        // RAW-only copies can omit the display entirely. In that case the
        // copy stream never checks the scan hash, and SeenSet ignores the
        // all-zero placeholder. Do not lose a receipt for an unknown photo.
        for group in &plan.groups {
            anyhow::ensure!(
                group.paths.is_empty() || group.id.hash != [0; 32] || group.paths.contains(&group.id.path),
                "Rescan {} before importing its RAW companion",
                group.id.path.display()
            );
        }
        maple_db::with_library_paths(db, || {
            let previous = lock_db(db).pending_imports(&self.root, &self.folder, &self.filename)?;
            let sources: Vec<_> = plan.sources().cloned().collect();
            let scanned = plan
                .groups
                .iter()
                .map(|group| (group.id.path.as_path(), group.id.hash))
                .collect();
            let summary = maple_import::CopyBatch {
                sources: &sources,
                destination: &self.root,
                folder_template: &self.folder,
                filename_template: &self.filename,
                previous: &previous,
            }
            .run_verified(
                &scanned,
                || cancel.load(Ordering::Relaxed),
                |source, dest| {
                    lock_db(db).record_import_copy(
                        &self.root,
                        &self.folder,
                        &self.filename,
                        source,
                        dest,
                    )
                },
                progress,
            )?;
            let landed = summary.destination_map();
            let mut landed_entries = Vec::new();
            for group in &mut plan.groups {
                if !group.paths.contains(&group.id.path) {
                    // RAW-only: claim each negative before the scanner can
                    // pair it with an unrelated JPEG of the same name. The
                    // display hash and embedding describe a different file.
                    for path in group.paths.iter().filter_map(|src| landed.get(src)) {
                        landed_entries.push(ImportEntry {
                            path: path.clone(),
                            raw_path: None,
                            content_hash: None,
                            embedding: None,
                            collections: group.collections.clone(),
                        });
                    }
                    continue;
                }
                // A requested display that failed is still part of a pair.
                // Keep its RAW receipt available for reconciliation on retry.
                let Some(path) = landed.get(&group.id.path) else { continue };
                let raw_path = group
                    .paths
                    .iter()
                    .filter(|src| **src != group.id.path && maple_import::is_raw_format(src))
                    .find_map(|src| landed.get(src).cloned());
                landed_entries.push(ImportEntry {
                    path: path.clone(),
                    raw_path,
                    content_hash: Some(group.id.hash),
                    embedding: group.embedding.take(),
                    collections: std::mem::take(&mut group.collections),
                });
            }
            let errors = insert_imported_images(db, &landed_entries, algorithm_key);
            let registered = landed_entries.len() - errors.len();
            let mut fresh = maple_state::SeenSet::new();
            let mut finished = Vec::new();
            let mut outcomes = HashMap::new();
            let failed_sources: HashSet<_> = summary
                .results
                .iter()
                .filter_map(|result| match result {
                    maple_import::CopyResult::Failed { source, .. }
                    | maple_import::CopyResult::Rescan { source } => Some(source),
                    maple_import::CopyResult::Ok { .. } => None,
                })
                .collect();
            for group in &plan.groups {
                let outcome = if group.paths.is_empty() {
                    CopyOutcome::Skipped
                } else if group.paths.iter().any(|source| {
                    failed_sources.contains(source)
                        || landed.get(source).is_some_and(|dest| errors.contains(dest))
                }) {
                    CopyOutcome::Failed
                } else if group.paths.iter().all(|source| landed.contains_key(source)) {
                    fresh.insert(&group.id.hash);
                    finished.extend(group.paths.iter().map(PathBuf::as_path));
                    CopyOutcome::Imported
                } else {
                    // A cancellation can leave even a partially copied group
                    // unattempted at the tail. Keep its receipts for retry.
                    CopyOutcome::Cancelled
                };
                outcomes.insert(group.id.clone(), outcome);
            }
            // Keep the receipts until history is durable. A closed window
            // must not lose the import decision or force a duplicate copy.
            if !fresh.is_empty() {
                fresh.merge_save_to_source(
                    &self.source,
                    &self.library,
                    maple_state::Record::Imported,
                )?;
            }
            lock_db(db).complete_imports(&self.root, &self.folder, &self.filename, &finished)?;
            Ok(CopyReport {
                summary,
                errors,
                registered,
                outcomes,
            })
        })
    }
}

/// One copied file, ready to insert into the library DB. Deliberately
/// excludes UI-only fields (decoded thumbnail, selection state) carried on
/// the import window's own per-entry struct.
struct ImportEntry {
    /// Library destination for the display file.
    pub path: PathBuf,
    /// Where this photo's companion RAW landed, if one was copied alongside
    /// the display file. `None` when the group had no raw, or the copy mode
    /// excluded it.
    pub raw_path: Option<PathBuf>,
    /// A verified display hash, or None to hash a standalone RAW on disk.
    pub content_hash: Option<[u8; 32]>,
    /// DINOv2 embedding computed during the SD-card scan, if stack detection
    /// was enabled and inference succeeded. Transferring it here means the
    /// background hasher never needs to recompute it for this image.
    pub embedding: Option<Vec<f32>>,
    /// Collections this photo should join on arrival — the import tags that
    /// were on the brush when the user marked it. Empty is the normal case.
    pub collections: Vec<i64>,
}

/// Insert freshly-copied files into the library DB. Best-effort per entry —
/// a metadata-read or insert failure for one file doesn't stop the rest.
///
/// `algorithm_key` identifies the embedding model (`StackSettings::algorithm_key`,
/// e.g. `"onnx:onnx-community/dinov2-small"`) under which any `embedding` on
/// an entry was computed.
fn insert_imported_images(
    db: &Arc<Mutex<maple_db::Database>>,
    entries: &[ImportEntry],
    algorithm_key: &str,
) -> HashSet<PathBuf> {
    let mut failed = HashSet::new();
    let mut memberships = Vec::new();
    for e in entries {
        let meta = match e.path.metadata() {
            Ok(meta) => meta,
            Err(err) => {
                tracing::warn!("import metadata {}: {err}", e.path.display());
                failed.insert(e.path.clone());
                continue;
            }
        };
        let result = (|| -> anyhow::Result<i64> {
            let hash = match e.content_hash {
                Some(hash) => hash,
                None => maple_import::read_metrics::measure(|| maple_import::content_hash(&e.path))?,
            };
            if let Some(raw) = &e.raw_path {
                let standalone = lock_db(db).image_id_for_path(raw)?.is_some();
                if standalone {
                    let raw_hash = maple_import::content_hash(raw)?;
                    return lock_db(db).reconcile_imported_raw(
                        &e.path,
                        &hash,
                        meta.len(),
                        raw,
                        &raw_hash,
                    );
                }
            }
            lock_db(db).register_import(&e.path, &hash, meta.len(), e.raw_path.as_deref())
        })();
        let image_id = match result {
            Ok(id) => id,
            Err(err) => {
                tracing::warn!("register import {}: {err}", e.path.display());
                failed.insert(e.path.clone());
                continue;
            }
        };
        if let Some(embedding) = &e.embedding {
            let blob: Vec<u8> = embedding.iter().flat_map(|f| f.to_le_bytes()).collect();
            if let Err(err) = lock_db(db).insert_image_hash(image_id, algorithm_key, &blob) {
                tracing::warn!(
                    "insert_imported_images: failed to store embedding for {}: {err}",
                    e.path.display()
                );
            }
        }
        memberships.extend(
            e.collections
                .iter()
                .map(|&collection| (collection, image_id)),
        );
    }
    // A deleted tag must not cost the import. Recompute each cover once.
    if !memberships.is_empty() {
        lock_db(db).add_images_to_collections(&memberships);
    }
    failed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::CopyGroup;
    use maple_db::Database;

    const KEY: &str = "onnx:test";

    /// A library DB plus a real file on disk to import into it —
    /// `insert_imported_images` reads the file's `metadata()`, so a path that
    /// does not exist is skipped entirely and every assertion below would
    /// pass vacuously.
    fn library(seed: impl FnOnce(&Database)) -> (Arc<Mutex<Database>>, tempfile::TempDir) {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = Database::open(&dir.path().join("library.db")).expect("open db");
        seed(&db);
        (Arc::new(Mutex::new(db)), dir)
    }

    fn photo(dir: &std::path::Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, format!("pixels for {name}")).expect("write photo");
        path
    }

    fn entry(path: PathBuf, collections: Vec<i64>) -> ImportEntry {
        ImportEntry {
            path,
            raw_path: None,
            content_hash: Some([7; 32]),
            embedding: None,
            collections,
        }
    }

    fn group(path: PathBuf, paths: Vec<PathBuf>, hash: [u8; 32]) -> CopyGroup {
        CopyGroup {
            id: PhotoId { path, hash },
            paths,
            embedding: None,
            collections: vec![],
        }
    }

    #[test]
    fn cancellation_keeps_partial_receipts_and_commits_only_completed_groups() {
        let (db, dir) = library(|_| {});
        let src = tempfile::tempdir().unwrap();
        let target = CopyTarget {
            source: src.path().to_owned(),
            library: dir.path().to_owned(),
            root: dir.path().join("photos"),
            folder: String::new(),
            filename: "{original}".into(),
        };
        std::fs::create_dir(&target.root).unwrap();
        let first = photo(src.path(), "first.jpg");
        let display = photo(src.path(), "pair.jpg");
        let raw = photo(src.path(), "pair.raf");
        let later = photo(src.path(), "later.jpg");
        let excluded = photo(src.path(), "excluded.jpg");
        let first_hash = maple_import::content_hash(&first).unwrap();
        let display_hash = maple_import::content_hash(&display).unwrap();
        let plan = CopyPlan {
            groups: vec![
                group(first.clone(), vec![first], first_hash),
                group(
                    display.clone(),
                    vec![display.clone(), raw.clone()],
                    display_hash,
                ),
                group(later.clone(), vec![later], [3; 32]),
                group(excluded, vec![], [4; 32]),
            ],
        };
        let ids: Vec<_> = plan.groups.iter().map(|g| g.id.clone()).collect();
        let cancel = AtomicBool::new(false);
        let result = target
            .execute(&db, plan, KEY, &cancel, |done, _| {
                if done == 2 {
                    cancel.store(true, Ordering::Relaxed);
                }
            })
            .unwrap();
        assert_eq!(result.outcomes[&ids[0]], CopyOutcome::Imported);
        assert_eq!(result.outcomes[&ids[1]], CopyOutcome::Cancelled);
        assert_eq!(result.outcomes[&ids[2]], CopyOutcome::Cancelled);
        assert_eq!(result.outcomes[&ids[3]], CopyOutcome::Skipped);
        let history = maple_state::SeenSet::load_replica(dir.path(), maple_state::Record::Imported);
        assert_eq!(history.len(), 1);
        assert!(history.contains(&ids[0].hash));
        assert_eq!(std::fs::read_dir(&target.root).unwrap().count(), 2);
        let pending = lock_db(&db)
            .pending_imports(&target.root, "", "{original}")
            .unwrap();
        assert_eq!(
            pending,
            HashMap::from([(display.clone(), target.root.join("pair.jpg"))])
        );
        let plan = CopyPlan {
            groups: vec![group(display.clone(), vec![display, raw], display_hash)],
        };
        let report = target
            .execute(&db, plan, KEY, &AtomicBool::new(false), |_, _| {})
            .unwrap();
        assert_eq!(report.outcomes[&ids[1]], CopyOutcome::Imported);
        assert_eq!((report.summary.reused, report.summary.copied), (1, 1));
    }

    #[test]
    fn restart_reuses_the_first_file_even_if_the_scanner_adopted_the_raw() {
        for missing in [0, 1] {
            let (db, dir) = library(|_| {});
            let src = tempfile::tempdir().unwrap();
            let target = CopyTarget {
                source: src.path().to_owned(),
                library: dir.path().to_owned(),
                root: dir.path().join("photos"),
                folder: String::new(),
                filename: "{original}".into(),
            };
            std::fs::create_dir(&target.root).unwrap();
            let names = ["a.jpg", "a.raf"];
            let files = names.map(|name| src.path().join(name));
            let run = |db: &Arc<Mutex<Database>>| {
                let plan = CopyPlan {
                    groups: vec![group(
                        files[0].clone(),
                        files.to_vec(),
                        maple_import::hash_bytes(b"pixels for a.jpg"),
                    )],
                };
                target
                    .execute(db, plan, KEY, &AtomicBool::new(false), |_, _| {})
                    .unwrap()
            };
            photo(src.path(), names[1 - missing]);
            let first = run(&db);
            assert_eq!(first.outcomes.values().next(), Some(&CopyOutcome::Failed));
            assert_eq!((first.summary.copied, first.summary.failed), (1, 1));
            assert!(
                maple_state::SeenSet::load_replica(dir.path(), maple_state::Record::Imported)
                    .is_empty()
            );
            drop(db);
            let db = Arc::new(Mutex::new(
                Database::open(&dir.path().join("library.db")).unwrap(),
            ));
            let scanner = maple_db::LibraryScanner::new(db.clone(), target.root.clone(), None);
            scanner.run_scan();
            if missing == 0 {
                assert!(
                    lock_db(&db)
                        .image_id_for_path(&target.root.join("a.raf"))
                        .unwrap()
                        .is_some()
                );
            }
            photo(src.path(), names[missing]);
            let retry = run(&db);
            assert!(
                maple_state::SeenSet::load_replica(dir.path(), maple_state::Record::Imported)
                    .contains(&maple_import::hash_bytes(b"pixels for a.jpg"))
            );
            assert_eq!(
                (retry.summary.copied, retry.summary.reused, retry.registered),
                (1, 1, 1)
            );
            scanner.run_scan();
            let guard = lock_db(&db);
            let rows = guard.all_paths().unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].0, target.root.join("a.jpg"));
            assert_eq!(rows[0].3, Some(target.root.join("a.raf")));
            assert_eq!(std::fs::read_dir(&target.root).unwrap().count(), 2);
            assert!(
                guard
                    .pending_imports(&target.root, "", "{original}")
                    .unwrap()
                    .is_empty()
            );
        }
    }

    #[test]
    fn replaced_display_cannot_be_published_or_reused_under_its_scanned_identity() {
        let (db, dir) = library(|_| {});
        let src = tempfile::tempdir().unwrap();
        let target = CopyTarget {
            source: src.path().to_owned(),
            library: dir.path().to_owned(),
            root: dir.path().join("photos"),
            folder: String::new(),
            filename: "{original}".into(),
        };
        std::fs::create_dir(&target.root).unwrap();
        let file = src.path().join("a.jpg");
        let dest = target.root.join("a.jpg");
        let run = |hash| {
            let plan = CopyPlan {
                groups: vec![group(file.clone(), vec![file.clone()], hash)],
            };
            target
                .execute(&db, plan, KEY, &AtomicBool::new(false), |_, _| {})
                .unwrap()
        };
        std::fs::write(&file, b"old photo").unwrap();
        let scanned = maple_import::content_hash(&file).unwrap();
        std::fs::write(&file, b"new photo").unwrap();
        for retry in [false, true] {
            if retry {
                // Both files match, yet neither matches the selected photo.
                std::fs::write(&dest, b"new photo").unwrap();
            }
            let report = run(scanned);
            assert!(matches!(
                &report.summary.results[0],
                maple_import::CopyResult::Rescan { source } if source == &file
            ));
            assert_eq!(report.outcomes.values().next(), Some(&CopyOutcome::Failed));
            assert_eq!(
                (
                    report.summary.failed,
                    report.summary.reused,
                    report.registered
                ),
                (1, 0, 0)
            );
            assert_eq!(
                std::fs::read_dir(&target.root).unwrap().count(),
                usize::from(retry)
            );
            assert!(lock_db(&db).image_id_for_path(&dest).unwrap().is_none());
            assert!(
                maple_state::SeenSet::load_replica(dir.path(), maple_state::Record::Imported)
                    .is_empty()
            );
        }

        let rescanned = maple_import::content_hash(&file).unwrap();
        let report = run(rescanned);
        assert_eq!((report.summary.reused, report.registered), (1, 1));
        let history = maple_state::SeenSet::load_replica(dir.path(), maple_state::Record::Imported);
        assert!(history.contains(&rescanned));
        assert!(!history.contains(&scanned));
    }

    #[test]
    fn failed_history_save_retains_receipt_until_retry_can_record_the_import() {
        let (db, dir) = library(|_| {});
        let src = tempfile::tempdir().unwrap();
        let target = CopyTarget {
            source: src.path().to_owned(),
            library: dir.path().to_owned(),
            root: dir.path().join("photos"),
            folder: String::new(),
            filename: "{original}".into(),
        };
        std::fs::create_dir(&target.root).unwrap();
        let display = photo(src.path(), "a.jpg");
        let hash = maple_import::content_hash(&display).unwrap();
        let history = maple_state::Record::Imported;
        let medium = target.source.join(history.on_medium());
        let replica = target.library.join(history.replica());
        std::fs::write(&medium, b"corrupt").unwrap();
        std::fs::create_dir(&replica).unwrap();
        let run = |paths, hash| {
            let plan = CopyPlan {
                groups: vec![group(display.clone(), paths, hash)],
            };
            target.execute(&db, plan, KEY, &AtomicBool::new(false), |_, _| {})
        };
        let pending = || lock_db(&db).pending_imports(&target.root, "", "{original}").unwrap();
        let raw = photo(src.path(), "a.raf");
        assert!(run(vec![raw], [0; 32]).is_err());
        assert!(pending().is_empty());
        assert!(run(vec![display.clone()], hash).is_err());
        assert_eq!(std::fs::read(&medium).unwrap(), b"corrupt");
        assert_eq!(pending()[&display], target.root.join("a.jpg"));

        std::fs::remove_dir(&replica).unwrap();
        let report = run(vec![display.clone()], hash).unwrap();
        assert_eq!((report.summary.reused, report.summary.copied), (1, 0));
        assert!(maple_state::SeenSet::load_replica(&target.library, history).contains(&hash));
        assert!(pending().is_empty());
        assert_eq!(std::fs::read_dir(&target.root).unwrap().count(), 1);
    }

    #[test]
    fn failed_registration_keeps_the_destination_for_retry() {
        let (db, dir) = library(|_| {});
        let src = tempfile::tempdir().unwrap();
        let target = CopyTarget {
            source: src.path().to_owned(),
            library: dir.path().to_owned(),
            root: dir.path().to_owned(),
            folder: String::new(),
            filename: "{original}".into(),
        };
        let path = target.root.join("a.jpg");
        lock_db(&db).insert_image(&path, &[9; 32], 1).unwrap();
        let file = photo(src.path(), "a.jpg");
        let report = target
            .execute(
                &db,
                CopyPlan {
                    groups: vec![group(
                        file.clone(),
                        vec![file.clone()],
                        maple_import::content_hash(&file).unwrap(),
                    )],
                },
                KEY,
                &AtomicBool::new(false),
                |_, _| {},
            )
            .unwrap();
        assert!(report.errors.contains(&path));
        assert_eq!(report.outcomes.values().next(), Some(&CopyOutcome::Failed));
        let guard = lock_db(&db);
        assert_eq!(
            guard
                .pending_imports(&target.root, "", "{original}")
                .unwrap()[&file],
            path
        );
        assert!(
            guard
                .pending_imports(&target.root, "different", "{original}")
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn an_imported_photo_joins_the_collections_it_was_marked_with() {
        let mut holiday = 0;
        let (db, dir) = library(|db| {
            holiday = db
                .create_collection("Holiday", "#B5543E", None)
                .expect("create");
        });
        let path = photo(dir.path(), "a.jpg");

        insert_imported_images(&db, &[entry(path.clone(), vec![holiday])], KEY);

        let guard = lock_db(&db);
        let id = guard
            .image_id_for_path(&path)
            .expect("lookup")
            .expect("row inserted");
        let joined: Vec<String> = guard
            .collections_for_image(id)
            .expect("collections")
            .into_iter()
            .map(|c| c.name)
            .collect();
        assert_eq!(joined, vec!["Holiday".to_string()]);
        assert_eq!(
            guard.all_collections_with_representatives().unwrap()[0].image_path,
            Some(path)
        );
    }

    #[test]
    fn an_untagged_import_joins_nothing() {
        let (db, dir) = library(|db| {
            db.create_collection("Holiday", "#B5543E", None)
                .expect("create");
        });
        let path = photo(dir.path(), "b.jpg");

        insert_imported_images(&db, &[entry(path.clone(), vec![])], KEY);

        let guard = lock_db(&db);
        let id = guard
            .image_id_for_path(&path)
            .expect("lookup")
            .expect("row inserted");
        assert!(
            guard
                .collections_for_image(id)
                .expect("collections")
                .is_empty()
        );
    }

    #[test]
    fn a_tag_deleted_between_marking_and_copying_does_not_cost_the_import() {
        // The brush records ids at mark time; the user can delete that
        // collection before hitting Copy. Tagging is best-effort like
        // everything else here — the photo still has to land in the library.
        let (db, dir) = library(|_| {});
        let path = photo(dir.path(), "c.jpg");

        insert_imported_images(&db, &[entry(path.clone(), vec![9999])], KEY);

        let guard = lock_db(&db);
        let id = guard
            .image_id_for_path(&path)
            .expect("lookup")
            .expect("row inserted");
        assert!(
            guard
                .collections_for_image(id)
                .expect("collections")
                .is_empty()
        );
    }

    #[test]
    fn two_photos_marked_under_different_brushes_land_in_different_collections() {
        let (mut holiday, mut portraits) = (0, 0);
        let (db, dir) = library(|db| {
            holiday = db
                .create_collection("Holiday", "#B5543E", None)
                .expect("create");
            portraits = db
                .create_collection("Portraits", "#3388FF", None)
                .expect("create");
        });
        let first = photo(dir.path(), "d.jpg");
        let second = photo(dir.path(), "e.jpg");

        insert_imported_images(
            &db,
            &[
                entry(first.clone(), vec![holiday]),
                entry(second.clone(), vec![portraits]),
            ],
            KEY,
        );

        let guard = lock_db(&db);
        let names = |path: &PathBuf| -> Vec<String> {
            let id = guard
                .image_id_for_path(path)
                .expect("lookup")
                .expect("row inserted");
            guard
                .collections_for_image(id)
                .expect("collections")
                .into_iter()
                .map(|c| c.name)
                .collect()
        };
        assert_eq!(names(&first), vec!["Holiday".to_string()]);
        assert_eq!(names(&second), vec!["Portraits".to_string()]);
    }
}
