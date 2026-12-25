//! Copy requests and session reconciliation, independent of the window and its row order.

use maple_import::{CopyMode, ImageFile, ImageGroup};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Distinguish identical photos at different source paths and a new photo
/// replacing an old one at the same path.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct PhotoId {
    pub path: PathBuf,
    pub hash: [u8; 32],
}

/// Snapshot all inputs once. A subsequent change of copy mode or selection
/// must not change which files the worker considers a complete group.
#[derive(Debug)]
pub struct CopyGroup {
    pub id: PhotoId,
    pub paths: Vec<PathBuf>,
    pub embedding: Option<Vec<f32>>,
    pub collections: Vec<i64>,
}

#[derive(Debug)]
pub struct CopyPlan {
    pub groups: Vec<CopyGroup>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CopyOutcome {
    Imported,
    Failed,
    Skipped,
    Cancelled,
}

impl CopyGroup {
    pub fn new(
        id: PhotoId,
        companions: &[PathBuf],
        embedding: Option<Vec<f32>>,
        collections: Vec<i64>,
        mode: CopyMode,
    ) -> Self {
        let group = ImageGroup {
            display: ImageFile {
                path: id.path.clone(),
                size: 0,
            },
            companions: companions
                .iter()
                .map(|path| ImageFile {
                    path: path.clone(),
                    size: 0,
                })
                .collect(),
        };
        Self {
            id,
            paths: group.paths_for_copy(mode),
            embedding,
            collections,
        }
    }
}

impl CopyPlan {
    pub fn sources(&self) -> impl Iterator<Item = &PathBuf> {
        self.groups.iter().flat_map(|group| &group.paths)
    }
}

/// A copy belongs to its worker even after a view closes. Cancellation is
/// explicit and cooperative, and the session stays busy until the worker
/// has persisted the results of any files already copied.
#[derive(Default)]
pub struct CopySession {
    running: Option<Running>,
}

#[derive(Default)]
struct Running {
    cancel: Arc<AtomicBool>,
    /// Re-marking a photo during the copy makes a *new* selection, even if
    /// the user chose exactly the same tags as the first time.
    changed: HashSet<PathBuf>,
}

impl CopySession {
    pub fn begin(&mut self, plan: &CopyPlan) -> Option<Arc<AtomicBool>> {
        if self.running.is_some() || plan.sources().next().is_none() {
            return None;
        }
        let running = self.running.insert(Running::default());
        Some(Arc::clone(&running.cancel))
    }

    pub fn cancel(&self) {
        if let Some(run) = &self.running {
            run.cancel.store(true, Ordering::Release);
        }
    }

    pub fn selection_changed(&mut self, source: &Path) {
        if let Some(run) = &mut self.running {
            run.changed.insert(source.to_owned());
        }
    }

    pub fn finish(&mut self, outcomes: HashMap<PhotoId, CopyOutcome>) -> CopyChanges {
        let Some(run) = self.running.take() else {
            return CopyChanges::default();
        };
        let mut changes = CopyChanges::default();
        for (id, result) in outcomes {
            if result == CopyOutcome::Imported {
                let update = if run.changed.contains(&id.path) {
                    SelectionUpdate::Preserve
                } else {
                    SelectionUpdate::Consume
                };
                changes.imported.insert(id.path, (id.hash, update));
            }
        }
        changes
    }

    pub fn worker_failed(&mut self) {
        self.running = None;
    }
}

#[derive(Default)]
pub struct CopyChanges {
    imported: HashMap<PathBuf, ([u8; 32], SelectionUpdate)>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SelectionUpdate {
    Consume,
    Preserve,
}

impl CopyChanges {
    /// Resolve against the live entry. If the file changed or a different
    /// photo now occupies its row, the old completion does not apply.
    pub fn imported(&self, path: &Path, hash: &[u8; 32]) -> Option<SelectionUpdate> {
        let (expected, update) = self.imported.get(path)?;
        (hash == expected).then_some(*update)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn photo(path: &str) -> PhotoId {
        PhotoId {
            path: path.into(),
            hash: [1; 32],
        }
    }

    fn plan() -> CopyPlan {
        CopyPlan {
            groups: ["a.jpg", "b.jpg"]
                .into_iter()
                .map(|path| CopyGroup::new(photo(path), &[], None, vec![7], CopyMode::All))
                .collect(),
        }
    }

    #[test]
    fn reselecting_a_photo_during_copy_preserves_its_new_marks() {
        let plan = plan();
        let mut session = CopySession::default();
        session.begin(&plan).unwrap();
        session.selection_changed(Path::new("a.jpg"));
        let changes = session.finish(HashMap::from([
            (photo("a.jpg"), CopyOutcome::Imported),
            (photo("b.jpg"), CopyOutcome::Imported),
        ]));
        assert_eq!(
            changes.imported(Path::new("b.jpg"), &[1; 32]),
            Some(SelectionUpdate::Consume)
        );
        assert_eq!(
            changes.imported(Path::new("a.jpg"), &[1; 32]),
            Some(SelectionUpdate::Preserve)
        );
        assert_eq!(changes.imported(Path::new("a.jpg"), &[2; 32]), None);
        assert_eq!(changes.imported(Path::new("c.jpg"), &[1; 32]), None);
    }

    #[test]
    fn cancellation_keeps_unfinished_groups_and_waits_for_the_worker() {
        let plan = plan();
        let mut session = CopySession::default();
        let cancel = session.begin(&plan).unwrap();
        session.cancel();
        assert!(cancel.load(Ordering::Acquire));
        assert!(session.begin(&plan).is_none());
        let changes = session.finish(HashMap::from([
            (photo("a.jpg"), CopyOutcome::Imported),
            (photo("b.jpg"), CopyOutcome::Cancelled),
        ]));
        assert_eq!(
            changes.imported(Path::new("a.jpg"), &[1; 32]),
            Some(SelectionUpdate::Consume)
        );
        assert_eq!(changes.imported(Path::new("b.jpg"), &[1; 32]), None);
        assert!(!session.begin(&plan).unwrap().load(Ordering::Acquire));
        session.worker_failed();
        assert!(session.begin(&plan).is_some());
    }

    #[test]
    fn closing_the_view_leaves_the_owned_request_running() {
        use crate::import::CopyTarget;
        use std::sync::{Mutex, mpsc};

        let src = tempfile::tempdir().unwrap();
        let dst = tempfile::tempdir().unwrap();
        let target = CopyTarget {
            source: src.path().to_owned(),
            library: dst.path().to_owned(),
            root: dst.path().join("photos"),
            folder: String::new(),
            filename: "{original}".into(),
        };
        std::fs::create_dir(&target.root).unwrap();
        let mut plan = plan();
        for group in &mut plan.groups {
            group.id.path = src.path().join(&group.id.path);
            group.paths = vec![group.id.path.clone()];
            std::fs::write(
                &group.id.path,
                group.id.path.file_name().unwrap().as_encoded_bytes(),
            )
            .unwrap();
            group.id.hash = maple_import::content_hash(&group.id.path).unwrap();
        }
        let db = maple_db::Database::open(&dst.path().join("library.db")).unwrap();
        let tag = db.create_collection("Trip", "#fff", None).unwrap();
        for group in &mut plan.groups {
            group.collections = vec![tag];
        }
        let db = Arc::new(Mutex::new(db));
        let mut session = CopySession::default();
        let cancel = session.begin(&plan).unwrap();
        let (tx, rx) = mpsc::sync_channel(0);
        let (resume, paused) = mpsc::channel();
        let worker_db = db.clone();
        let worker = std::thread::spawn(move || {
            target.execute(&worker_db, plan, "test", &cancel, |done, _| {
                let _ = tx.send(done);
                if done == 1 {
                    paused.recv().unwrap();
                }
            })
        });
        assert_eq!(rx.recv().unwrap(), 1);
        drop(session);
        drop(rx);
        resume.send(()).unwrap();
        let report = worker.join().unwrap().unwrap();
        assert_eq!(report.registered, 2);
        let guard = maple_db::lock_db(&db);
        assert_eq!(guard.all_collections().unwrap()[0].image_count, 2);
        let history = maple_state::SeenSet::load_replica(dst.path(), maple_state::Record::Imported);
        assert_eq!(history.len(), 2);
    }

    /// Exit with a copy in flight: the application cancels the session, then
    /// waits for its owned worker. The file already copied is registered and
    /// recorded, and the rest is left for a retry rather than cut off mid-file.
    #[test]
    fn shutdown_during_a_copy_cancels_and_waits_for_the_worker() {
        use crate::import::CopyTarget;
        use maple_db::worker::Workers;
        use std::sync::{Mutex, mpsc};
        use std::time::Duration;

        let src = tempfile::tempdir().unwrap();
        let dst = tempfile::tempdir().unwrap();
        let target = CopyTarget {
            source: src.path().to_owned(),
            library: dst.path().to_owned(),
            root: dst.path().join("photos"),
            folder: String::new(),
            filename: "{original}".into(),
        };
        std::fs::create_dir(&target.root).unwrap();
        let mut plan = plan();
        for group in &mut plan.groups {
            group.id.path = src.path().join(&group.id.path);
            group.paths = vec![group.id.path.clone()];
            std::fs::write(&group.id.path, group.id.path.file_name().unwrap().as_encoded_bytes())
                .unwrap();
            group.id.hash = maple_import::content_hash(&group.id.path).unwrap();
            group.collections.clear();
        }
        let ids: Vec<_> = plan.groups.iter().map(|g| g.id.clone()).collect();
        let db = Arc::new(Mutex::new(
            maple_db::Database::open(&dst.path().join("library.db")).unwrap(),
        ));

        let workers = Workers::new();
        let mut session = CopySession::default();
        let cancel = session.begin(&plan).unwrap();
        let (progress, first_done) = mpsc::channel();
        let (resume, paused) = mpsc::channel::<()>();
        let (report_tx, report) = mpsc::channel();
        let worker_db = db.clone();
        workers
            .spawn("maple-import-copy", move |_stop| {
                let result = target.execute(&worker_db, plan, "test", &cancel, |done, _| {
                    if done == 1 {
                        progress.send(()).unwrap();
                        paused.recv().unwrap();
                    }
                });
                report_tx.send(result.unwrap()).unwrap();
            })
            .unwrap();

        first_done.recv_timeout(Duration::from_secs(5)).unwrap();
        // The event loop has returned: cancel, then wait for owned work.
        session.cancel();
        resume.send(()).unwrap();
        assert!(workers.shutdown(Duration::from_secs(5)).is_empty());

        let report = report.try_recv().expect("the worker finished before shutdown returned");
        assert_eq!(report.outcomes[&ids[0]], CopyOutcome::Imported);
        assert_eq!(report.outcomes[&ids[1]], CopyOutcome::Cancelled);
        assert_eq!(report.registered, 1);
        let history = maple_state::SeenSet::load_replica(dst.path(), maple_state::Record::Imported);
        assert_eq!(history.len(), 1);
        assert!(history.contains(&ids[0].hash));
    }

    #[test]
    fn raw_only_requires_an_actual_raw_source() {
        let mut plan = CopyPlan {
            groups: vec![CopyGroup::new(
                photo("a.jpg"),
                &[],
                None,
                vec![],
                CopyMode::RawOnly,
            )],
        };
        let mut session = CopySession::default();
        assert!(session.begin(&plan).is_none());
        plan.groups.push(CopyGroup::new(
            photo("b.jpg"),
            &["b.raf".into()],
            None,
            vec![],
            CopyMode::RawOnly,
        ));
        assert_eq!(
            plan.sources().cloned().collect::<Vec<_>>(),
            [PathBuf::from("b.raf")]
        );
        assert!(session.begin(&plan).is_some());
    }
}
