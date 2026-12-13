//! The job queue: submission order, run state, and output reservations.
//!
//! Plain data with no threads in it — the dispatcher in `maple-ui` (or a
//! test) asks for the next job, reports stage changes and a terminal result.
//! Everything that must never happen twice is decided here: a destination is
//! reserved when a job is created and released only when the job is
//! cancelled or replaced before it ran; a saved file is never re-targeted.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::naming::{render_stem, Reservations};
use crate::session::{Job, JobId, JobState, Session};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct JobQueue {
    next_id: u64,
    /// Submission order. Never reordered.
    jobs: Vec<Job>,
    #[serde(default)]
    pub paused: bool,
}

/// Why a submission was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubmitError {
    /// The photo already has a queued job; the user must choose Replace.
    AlreadyQueued(JobId),
    /// The photo has a running or saved job; the user must choose New version.
    AlreadyExported(JobId),
    OutOfRange,
}

impl std::fmt::Display for SubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AlreadyQueued(_) => write!(f, "this photo is already queued — use Replace queued export"),
            Self::AlreadyExported(_) => write!(f, "this photo was already exported — use Export new version"),
            Self::OutOfRange => write!(f, "no such photo in this export"),
        }
    }
}

/// What to do when a photo already has a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resubmit {
    /// Refuse — the default for Export & Next, so moving through the
    /// session twice cannot create duplicates.
    No,
    /// Swap the queued job for a new one with the current draft.
    ReplaceQueued,
    /// Keep the earlier output and add another under a new name.
    NewVersion,
}

impl JobQueue {
    pub fn jobs(&self) -> &[Job] {
        &self.jobs
    }

    pub fn get(&self, id: JobId) -> Option<&Job> {
        self.jobs.iter().find(|j| j.id == id)
    }

    fn get_mut(&mut self, id: JobId) -> Option<&mut Job> {
        self.jobs.iter_mut().find(|j| j.id == id)
    }

    /// Reservations implied by the queue: every non-cancelled job's
    /// destination and source, plus every source path of `session`. Rebuilt rather than
    /// stored so a persisted queue can never disagree with itself.
    pub fn reservations(&self, session: Option<&Session>) -> Reservations {
        let mut r = Reservations::new();
        for j in &self.jobs {
            if j.state != JobState::Cancelled {
                r.hold(&j.destination);
            }
            // Originals of earlier sessions stay off limits too.
            r.hold(&j.source.path);
        }
        if let Some(s) = session {
            for src in &s.sources {
                r.hold(&src.path);
                if let Some(raw) = &src.raw_path {
                    r.hold(raw);
                }
            }
        }
        r
    }

    /// The destination photo `index` would get now, without reserving it.
    pub fn preview_destination(&self, session: &Session, index: usize, exists: impl Fn(&Path) -> bool) -> PathBuf {
        let (stem, ext) = stem_ext(session, index);
        self.reservations(Some(session)).peek(&session.output.dir, &stem, ext, exists)
    }

    /// Commit photo `index`'s current draft as a job.
    pub fn submit(
        &mut self,
        session: &mut Session,
        index: usize,
        mode: Resubmit,
        exists: impl Fn(&Path) -> bool,
    ) -> Result<JobId, SubmitError> {
        if index >= session.len() {
            return Err(SubmitError::OutOfRange);
        }
        let latest = session.jobs_for(index).last().copied();
        let latest_state = latest.and_then(|id| self.get(id)).map(|j| j.state);
        let replacing = match (latest, latest_state, mode) {
            (Some(id), Some(JobState::Queued), Resubmit::No) => return Err(SubmitError::AlreadyQueued(id)),
            (Some(id), Some(s), Resubmit::No) if s != JobState::Cancelled => {
                return Err(SubmitError::AlreadyExported(id))
            }
            (Some(id), Some(JobState::Queued), Resubmit::ReplaceQueued) => Some(id),
            (Some(id), Some(JobState::Running | JobState::Saved | JobState::Failed), Resubmit::ReplaceQueued) => {
                // Too late to replace; the caller offered the wrong button.
                return Err(SubmitError::AlreadyExported(id));
            }
            _ => None,
        };

        // Replacing a queued job takes over its slot and, if still free, its name.
        let (dest, slot) = match replacing {
            Some(old) => {
                let pos = self.jobs.iter().position(|j| j.id == old).expect("job listed");
                let dest = self.jobs[pos].destination.clone();
                self.jobs[pos].state = JobState::Cancelled;
                (dest, Some(pos))
            }
            None => {
                let (stem, ext) = stem_ext(session, index);
                let mut r = self.reservations(Some(session));
                (r.reserve(&session.output.dir.clone(), &stem, ext, exists), None)
            }
        };

        self.next_id += 1;
        let id = JobId(self.next_id);
        let job = Job::from_session(id, session, index, dest);
        match slot {
            Some(pos) => {
                // The replaced job stays in the list as cancelled (history),
                // the new one takes its place in the order.
                self.jobs.insert(pos + 1, job);
                session.replace_submission(index, replacing.unwrap(), id);
            }
            None => {
                self.jobs.push(job);
                session.record_submission(index, id);
            }
        }
        Ok(id)
    }

    /// The next job to run: the first queued one, unless paused or one is
    /// already running (one job at a time).
    pub fn next_dispatchable(&self) -> Option<JobId> {
        if self.paused || self.jobs.iter().any(|j| j.state == JobState::Running) {
            return None;
        }
        self.jobs.iter().find(|j| j.state == JobState::Queued).map(|j| j.id)
    }

    pub fn start(&mut self, id: JobId) {
        if let Some(j) = self.get_mut(id)
            && j.state == JobState::Queued {
                j.state = JobState::Running;
                j.attempts += 1;
                j.error = None;
            }
    }

    pub fn set_stage(&mut self, id: JobId, stage: impl Into<String>) {
        if let Some(j) = self.get_mut(id) {
            j.stage = Some(stage.into());
        }
    }

    pub fn finish(&mut self, id: JobId, result: Result<(), String>) {
        if let Some(j) = self.get_mut(id) {
            if j.state != JobState::Running {
                return;
            }
            j.stage = None;
            match result {
                Ok(()) => j.state = JobState::Saved,
                Err(e) => {
                    j.state = JobState::Failed;
                    j.error = Some(e);
                }
            }
        }
    }

    /// Cancel every queued job (running and finished ones are untouched).
    pub fn cancel_pending(&mut self) -> usize {
        let mut n = 0;
        for j in &mut self.jobs {
            if j.state == JobState::Queued {
                j.state = JobState::Cancelled;
                n += 1;
            }
        }
        n
    }

    pub fn cancel(&mut self, id: JobId) -> bool {
        match self.get_mut(id) {
            Some(j) if j.state == JobState::Queued => {
                j.state = JobState::Cancelled;
                true
            }
            _ => false,
        }
    }

    /// Requeue failed jobs. Each keeps its id, settings and destination.
    pub fn retry_failed(&mut self) -> usize {
        let mut n = 0;
        for j in &mut self.jobs {
            if j.state == JobState::Failed {
                j.state = JobState::Queued;
                n += 1;
            }
        }
        n
    }

    /// After a restart: a job recorded as running was interrupted. If its
    /// output was published it is saved; otherwise it failed and may be
    /// retried. Never re-runs a job whose file exists.
    pub fn reconcile(&mut self, exists: impl Fn(&Path) -> bool) {
        for j in &mut self.jobs {
            if j.state == JobState::Running {
                j.stage = None;
                if exists(&j.destination) {
                    j.state = JobState::Saved;
                } else {
                    j.state = JobState::Failed;
                    j.error = Some("interrupted — Maple closed during the export".into());
                }
            }
        }
    }

    pub fn counts(&self) -> Counts {
        let mut c = Counts::default();
        for j in &self.jobs {
            match j.state {
                JobState::Queued => c.queued += 1,
                JobState::Running => c.running += 1,
                JobState::Saved => c.saved += 1,
                JobState::Failed => c.failed += 1,
                JobState::Cancelled => c.cancelled += 1,
            }
        }
        c
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counts {
    pub queued: usize,
    pub running: usize,
    pub saved: usize,
    pub failed: usize,
    pub cancelled: usize,
}

impl Counts {
    pub fn active(&self) -> usize {
        self.queued + self.running
    }
}

fn stem_ext(session: &Session, index: usize) -> (String, &'static str) {
    let stem = render_stem(
        &session.output.naming,
        &session.sources[index],
        &session.collection_name,
        index,
        session.len(),
    );
    (stem, session.output.format.extension())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::tests::{session, src};

    fn no_files(_: &Path) -> bool {
        false
    }

    #[test]
    fn changing_drafts_or_collection_after_submission_leaves_jobs_and_order() {
        let mut s = session(3);
        s.output.dir = PathBuf::from("/out");
        let mut q = JobQueue::default();
        let a = q.submit(&mut s, 2, Resubmit::No, no_files).unwrap();
        let b = q.submit(&mut s, 0, Resubmit::No, no_files).unwrap();
        let before = q.jobs().to_vec();

        let mut e = s.draft(0).edits;
        e.geometry.angle_deg = 7.0;
        s.set_edits(0, e);
        s.sources.remove(1);
        s.sources.push(src(50, "new.jpg"));

        assert_eq!(q.jobs(), &before[..]);
        assert_eq!(q.jobs().iter().map(|j| j.id).collect::<Vec<_>>(), vec![a, b]);
    }

    #[test]
    fn a_second_submit_is_refused_until_the_user_chooses() {
        let mut s = session(1);
        let mut q = JobQueue::default();
        let a = q.submit(&mut s, 0, Resubmit::No, no_files).unwrap();
        assert_eq!(q.submit(&mut s, 0, Resubmit::No, no_files), Err(SubmitError::AlreadyQueued(a)));

        let b = q.submit(&mut s, 0, Resubmit::ReplaceQueued, no_files).unwrap();
        assert_eq!(q.get(a).unwrap().state, JobState::Cancelled);
        assert_eq!(q.get(b).unwrap().destination, q.get(a).unwrap().destination);
        assert_eq!(s.jobs_for(0), &[b]);

        q.start(b);
        assert_eq!(q.submit(&mut s, 0, Resubmit::ReplaceQueued, no_files), Err(SubmitError::AlreadyExported(b)));
        let c = q.submit(&mut s, 0, Resubmit::NewVersion, no_files).unwrap();
        assert_ne!(q.get(c).unwrap().destination, q.get(b).unwrap().destination);
        assert_eq!(s.jobs_for(0), &[b, c]);
    }

    #[test]
    fn pending_jobs_reserve_names_across_duplicate_stems() {
        let mut s = session(2);
        s.output.dir = PathBuf::from("/out");
        s.sources[1].filename = s.sources[0].filename.clone();
        let mut q = JobQueue::default();
        let a = q.submit(&mut s, 0, Resubmit::No, no_files).unwrap();
        let b = q.submit(&mut s, 1, Resubmit::No, no_files).unwrap();
        assert_eq!(q.get(a).unwrap().destination, PathBuf::from("/out/IMG_0000.jpg"));
        assert_eq!(q.get(b).unwrap().destination, PathBuf::from("/out/IMG_0000-2.jpg"));
    }

    #[test]
    fn exporting_beside_the_originals_never_targets_one() {
        let mut s = session(1);
        s.output.dir = PathBuf::from("/lib");
        s.sources[0].filename = "IMG_0000.jpg".into();
        s.sources[0].path = PathBuf::from("/lib/IMG_0000.jpg");
        let mut q = JobQueue::default();
        // Pretend the file is not on disk; the source reservation still holds.
        let a = q.submit(&mut s, 0, Resubmit::No, no_files).unwrap();
        assert_eq!(q.get(a).unwrap().destination, PathBuf::from("/lib/IMG_0000-2.jpg"));
    }

    #[test]
    fn one_at_a_time_and_pause() {
        let mut s = session(2);
        let mut q = JobQueue::default();
        let a = q.submit(&mut s, 0, Resubmit::No, no_files).unwrap();
        let b = q.submit(&mut s, 1, Resubmit::No, no_files).unwrap();
        let a_dest = q.get(a).unwrap().destination.clone();
        assert_eq!(q.next_dispatchable(), Some(a));
        q.start(a);
        assert_eq!(q.next_dispatchable(), None);
        q.finish(a, Err("disk full".into()));
        q.paused = true;
        assert_eq!(q.next_dispatchable(), None);
        q.paused = false;
        assert_eq!(q.next_dispatchable(), Some(b));
        q.start(b);
        q.finish(b, Ok(()));
        assert_eq!(q.retry_failed(), 1);
        assert_eq!(q.next_dispatchable(), Some(a));
        assert_eq!(q.get(a).unwrap().destination, a_dest, "a retry keeps its name");
    }

    #[test]
    fn reconcile_trusts_a_published_file_and_fails_the_rest() {
        let mut s = session(2);
        let mut q = JobQueue::default();
        let a = q.submit(&mut s, 0, Resubmit::No, no_files).unwrap();
        let b = q.submit(&mut s, 1, Resubmit::No, no_files).unwrap();
        q.start(a);
        let done = q.get(a).unwrap().destination.clone();
        // Simulate b also recorded running (e.g. older build).
        q.jobs.iter_mut().find(|j| j.id == b).unwrap().state = JobState::Running;
        q.reconcile(|p| p == done);
        assert_eq!(q.get(a).unwrap().state, JobState::Saved);
        assert_eq!(q.get(b).unwrap().state, JobState::Failed);
    }

    #[test]
    fn cancelling_releases_the_name() {
        let mut s = session(2);
        s.sources[1].filename = s.sources[0].filename.clone();
        let mut q = JobQueue::default();
        let a = q.submit(&mut s, 0, Resubmit::No, no_files).unwrap();
        assert!(q.cancel(a));
        let b = q.submit(&mut s, 1, Resubmit::No, no_files).unwrap();
        assert_eq!(q.get(b).unwrap().destination, q.get(a).unwrap().destination);
    }
}
