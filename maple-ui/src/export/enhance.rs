//! The app's handle on the persistent enhancement worker. The job itself
//! (who does which step, the protocol, recovery) is `maple_export::worker`;
//! this only decides where the worker's log and scratch files live.

use maple_export::export::Reader;
use maple_export::Job;

/// Started on the first job that needs a model and kept for the next; it
/// lives on the dispatcher's thread, so preview work never touches it.
pub(crate) struct WorkerHandle(maple_export::worker::WorkerHandle);

impl Default for WorkerHandle {
    fn default() -> Self {
        Self(maple_export::worker::WorkerHandle::new(None, super::store_dir().join("enhance-worker.log")))
    }
}

/// Per-job interchange files, under the export state rather than the system
/// temp dir: a 24 MP frame is ~300 MB as float32, which a tmpfs `/tmp`
/// would hold in RAM.
pub(crate) fn scratch_dir() -> std::path::PathBuf {
    super::store_dir().join("work")
}

pub(crate) fn run_job(worker: &mut WorkerHandle, job: &Job, read: Reader, progress: &mut dyn FnMut(&str)) -> Result<(), String> {
    maple_export::worker::run_job(&mut worker.0, job, read, &scratch_dir(), progress)
}
