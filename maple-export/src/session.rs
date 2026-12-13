//! The export session: a frozen snapshot of what is being exported, one
//! editable draft per photo, and the record of what has been submitted.
//!
//! Three lifetimes, kept apart on purpose:
//!
//! * The **snapshot** (`sources`) is taken once, when the user confirms the
//!   setup modal. Adding to or removing from the collection afterwards does
//!   not move a photo in or out of the session, and the index of every
//!   photo is stable for the session's life.
//! * A **draft** is mutable and belongs to the session. Opening a photo that
//!   has none reads the session defaults; the first edit materialises one.
//! * A **job** ([`crate::Job`]) is created by submitting a draft and carries
//!   its own copy of the source identity, edits, output settings and
//!   reserved destination. Nothing later — not a new draft, not a changed
//!   collection, not another submission — can reach into it.
//!
//! Records hold references and numbers only; pixels are loaded on demand.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::scope::ScopeKind;
use crate::settings::{Edits, OutputSettings};

/// Identity of one source photo, copied out of the library at snapshot time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceRef {
    pub image_id: i64,
    /// BLAKE3 of the display file, hex. Rechecked before rendering.
    pub hash: String,
    /// Display file as the library knows it. For a remote row this names a
    /// file on the origin device and is never opened here.
    pub path: PathBuf,
    pub raw_path: Option<PathBuf>,
    pub filename: String,
    /// Bytes live on another device (`locality = 'remote'`); fetched through
    /// the relay into memory only.
    pub remote: bool,
    pub origin_device: Option<String>,
    pub taken_at: Option<i64>,
    /// Stored (pre-orientation) dimensions, when the library knows them.
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// EXIF orientation 1..=8 (1 when unknown).
    pub orientation: u8,
}

impl SourceRef {
    /// Display filename stem, used by naming templates.
    pub fn stem(&self) -> &str {
        match self.filename.rfind('.') {
            Some(i) if i > 0 => &self.filename[..i],
            _ => &self.filename,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    Interactive,
    Automatic,
}

/// One photo's editable settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct Draft {
    pub edits: Edits,
    /// Seen in the editor at least once. "Apply to remaining" skips
    /// reviewed photos so it cannot overwrite a decision.
    pub reviewed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct JobId(pub u64);

impl std::fmt::Display for JobId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "job-{}", self.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    pub id: String,
    pub collection_id: i64,
    pub collection_name: String,
    pub scope: ScopeKind,
    pub mode: Mode,
    /// Frozen at confirmation; index = position in the session.
    pub sources: Vec<SourceRef>,
    /// Starting point for every photo without a draft.
    pub defaults: Edits,
    pub output: OutputSettings,
    /// The photo the editor shows.
    pub position: usize,
    #[serde(default)]
    pub drafts: BTreeMap<usize, Draft>,
    #[serde(default)]
    pub skipped: BTreeSet<usize>,
    /// Jobs submitted per photo, oldest first. More than one only through an
    /// explicit "Export new version".
    #[serde(default)]
    pub submitted: BTreeMap<usize, Vec<JobId>>,
}

impl Session {
    /// Freeze `sources` into a new session.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: impl Into<String>,
        collection_id: i64,
        collection_name: impl Into<String>,
        scope: ScopeKind,
        mode: Mode,
        sources: Vec<SourceRef>,
        defaults: Edits,
        output: OutputSettings,
    ) -> Self {
        Self {
            id: id.into(),
            collection_id,
            collection_name: collection_name.into(),
            scope,
            mode,
            sources,
            defaults,
            output,
            position: 0,
            drafts: BTreeMap::new(),
            skipped: BTreeSet::new(),
            submitted: BTreeMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.sources.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }

    /// The draft for photo `index`: its own if it has one, else the defaults.
    pub fn draft(&self, index: usize) -> Draft {
        self.drafts
            .get(&index)
            .copied()
            .unwrap_or(Draft { edits: self.defaults, reviewed: false })
    }

    /// Replace photo `index`'s edits. Only this photo's draft changes.
    pub fn set_edits(&mut self, index: usize, edits: Edits) {
        let mut d = self.draft(index);
        d.edits = edits;
        self.drafts.insert(index, d);
    }

    pub fn mark_reviewed(&mut self, index: usize) {
        let mut d = self.draft(index);
        d.reviewed = true;
        self.drafts.insert(index, d);
    }

    /// Copy colour, enhancement and size from `from` to every photo after it
    /// that is neither reviewed nor submitted. Framing is never copied.
    /// Returns how many drafts changed. Defaults change too, so photos with
    /// no draft yet pick the settings up when first opened.
    pub fn apply_to_remaining(&mut self, from: usize) -> usize {
        let src = self.draft(from).edits;
        // Defaults are about to change; photos *before* `from` that still
        // read them must keep what they had.
        for i in 0..=from.min(self.len().saturating_sub(1)) {
            if !self.drafts.contains_key(&i) {
                self.drafts.insert(i, self.draft(i));
            }
        }
        let mut n = 0;
        for i in from + 1..self.len() {
            if self.submitted.contains_key(&i) || self.draft(i).reviewed {
                continue;
            }
            if let Some(d) = self.drafts.get_mut(&i) {
                d.edits = d.edits.with_shared_from(&src);
            }
            n += 1;
        }
        self.defaults = self.defaults.with_shared_from(&src);
        n
    }

    pub fn jobs_for(&self, index: usize) -> &[JobId] {
        self.submitted.get(&index).map(Vec::as_slice).unwrap_or(&[])
    }

    pub fn record_submission(&mut self, index: usize, job: JobId) {
        // Pin the draft: a submitted photo must keep showing what it was
        // submitted with, even if the defaults change later.
        self.drafts.insert(index, self.draft(index));
        self.skipped.remove(&index);
        self.submitted.entry(index).or_default().push(job);
    }

    /// Drop `old` from photo `index`'s submissions and record `new` in its
    /// place (Replace queued export).
    pub fn replace_submission(&mut self, index: usize, old: JobId, new: JobId) {
        let v = self.submitted.entry(index).or_default();
        match v.iter().position(|j| *j == old) {
            Some(p) => v[p] = new,
            None => v.push(new),
        }
    }

    pub fn skip(&mut self, index: usize) {
        if !self.submitted.contains_key(&index) {
            self.skipped.insert(index);
        }
    }

    /// Indices not yet submitted or skipped, in snapshot order.
    pub fn remaining(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.len()).filter(|i| !self.submitted.contains_key(i) && !self.skipped.contains(i))
    }
}

/// A committed export of one photo. Immutable apart from its run state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Job {
    pub id: JobId,
    pub session_id: String,
    /// Position of the photo in its session.
    pub index: usize,
    pub source: SourceRef,
    pub edits: Edits,
    pub output: OutputSettings,
    /// Reserved, collision-free output path.
    pub destination: PathBuf,
    pub state: JobState,
    /// The stage currently running, for progress display.
    #[serde(default)]
    pub stage: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub attempts: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Queued,
    Running,
    Saved,
    Failed,
    Cancelled,
}

impl JobState {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Saved | Self::Failed | Self::Cancelled)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Saved => "saved",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

impl Job {
    /// Build a job from photo `index` of `session` — a deep copy, so the
    /// session may change freely afterwards.
    pub fn from_session(id: JobId, session: &Session, index: usize, destination: PathBuf) -> Job {
        Job {
            id,
            session_id: session.id.clone(),
            index,
            source: session.sources[index].clone(),
            edits: session.draft(index).edits,
            output: session.output.clone(),
            destination,
            state: JobState::Queued,
            stage: None,
            error: None,
            attempts: 0,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::settings::SrBackend;

    pub(crate) fn src(id: i64, name: &str) -> SourceRef {
        SourceRef {
            image_id: id,
            hash: format!("{id:064x}"),
            path: PathBuf::from(format!("/lib/{name}")),
            raw_path: None,
            filename: name.to_owned(),
            remote: false,
            origin_device: None,
            taken_at: None,
            width: Some(400),
            height: Some(300),
            orientation: 1,
        }
    }

    pub(crate) fn session(n: usize) -> Session {
        let sources = (0..n).map(|i| src(i as i64 + 1, &format!("IMG_{i:04}.JPG"))).collect();
        Session::new(
            "s1",
            7,
            "Walk",
            ScopeKind::Collection,
            Mode::Interactive,
            sources,
            Edits::default(),
            OutputSettings::default(),
        )
    }

    #[test]
    fn a_job_is_a_copy_the_draft_cannot_reach() {
        let mut s = session(3);
        let mut e = s.draft(0).edits;
        e.geometry.angle_deg = 5.0;
        s.set_edits(0, e);
        let job = Job::from_session(JobId(1), &s, 0, PathBuf::from("/out/a.jpg"));
        s.record_submission(0, job.id);

        // Edit the draft and the snapshot afterwards.
        e.geometry.angle_deg = -3.0;
        e.enhancement.backend = SrBackend::Kandinsky;
        s.set_edits(0, e);
        s.sources[0].filename = "changed.jpg".into();
        s.sources.push(src(99, "late.jpg"));

        assert_eq!(job.edits.geometry.angle_deg, 5.0);
        assert_eq!(job.edits.enhancement.backend, SrBackend::Off);
        assert_eq!(job.source.filename, "IMG_0000.JPG");
    }

    #[test]
    fn editing_one_draft_leaves_the_next_unchanged() {
        let mut s = session(2);
        let mut e = s.draft(0).edits;
        e.adjustments.brightness = 40.0;
        s.set_edits(0, e);
        assert_eq!(s.draft(1).edits, Edits::default());
    }

    #[test]
    fn apply_to_remaining_keeps_framing_and_skips_reviewed_and_submitted() {
        let mut s = session(4);
        // Photo 2 has its own crop; photo 3 was reviewed; photo 1 submitted.
        let mut framed = s.draft(2).edits;
        framed.geometry.angle_deg = 2.0;
        s.set_edits(2, framed);
        s.mark_reviewed(3);
        s.record_submission(1, JobId(1));

        let mut e = s.draft(0).edits;
        e.adjustments.temperature = 30.0;
        e.geometry.angle_deg = 9.0;
        s.set_edits(0, e);
        assert_eq!(s.apply_to_remaining(0), 1);

        assert_eq!(s.draft(2).edits.adjustments.temperature, 30.0);
        assert_eq!(s.draft(2).edits.geometry.angle_deg, 2.0, "framing stays");
        assert_eq!(s.draft(3).edits.adjustments.temperature, 0.0, "reviewed");
        assert_eq!(s.draft(1).edits.adjustments.temperature, 0.0, "submitted untouched");
    }

    #[test]
    fn records_round_trip_through_json_with_explicit_zeroes() {
        let mut s = session(1);
        let mut e = s.draft(0).edits;
        e.enhancement.backend = SrBackend::Kandinsky;
        e.enhancement.kandinsky.guard = 0.0;
        e.enhancement.kandinsky.creativity = 0;
        e.enhancement.seedvr2.guard = Some(0.0);
        e.enhancement.sr_strength = 0.0;
        s.set_edits(0, e);
        let json = serde_json::to_string(&s).unwrap();
        let back: Session = serde_json::from_str(&json).unwrap();
        assert_eq!(back.draft(0).edits, e);
    }

    #[test]
    fn skip_then_submit_leaves_only_the_submission() {
        let mut s = session(2);
        s.skip(0);
        assert_eq!(s.remaining().collect::<Vec<_>>(), vec![1]);
        s.record_submission(0, JobId(4));
        assert!(!s.skipped.contains(&0));
        s.skip(0);
        assert!(!s.skipped.contains(&0), "a submitted photo cannot be skipped");
    }
}
