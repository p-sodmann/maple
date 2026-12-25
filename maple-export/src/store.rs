//! Local persistence: the remembered setup choices, and the live session
//! with its queue, so an interrupted export can be retried after a restart.
//!
//! JSON under `config_dir()/exports/`, written to a scratch file and renamed
//! so a crash mid-write leaves the previous state rather than a torn one.
//! Deliberately not `settings.toml`, whose save is non-atomic and drops the
//! file's comments.

use std::path::{Path, PathBuf};

use serde::{de::DeserializeOwned, Deserialize, Serialize};

use crate::looks::Looks;
use crate::queue::JobQueue;
use crate::session::{Mode, Session};
use crate::settings::{Edits, OutputSettings};

/// Setup choices remembered from the last export.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Prefs {
    pub output: OutputSettings,
    pub defaults: Edits,
    pub mode: Mode,
}

/// The session and queue, persisted together.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct State {
    pub session: Option<Session>,
    pub queue: JobQueue,
}

#[derive(Debug, Clone)]
pub struct Store {
    dir: PathBuf,
}

impl Store {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn load_prefs(&self) -> Prefs {
        self.read("prefs.json").unwrap_or_default()
    }

    pub fn save_prefs(&self, prefs: &Prefs) -> anyhow::Result<()> {
        self.write("prefs.json", prefs)
    }

    /// The persisted state; a missing or unreadable file is an empty state
    /// (logged), never an error that would stop Maple starting.
    pub fn load_state(&self) -> State {
        self.read("state.json").unwrap_or_default()
    }

    pub fn save_state(&self, state: &State) -> anyhow::Result<()> {
        self.write("state.json", state)
    }

    /// Per-photo looks remembered across exports ([`crate::looks`]).
    pub fn load_looks(&self) -> Looks {
        self.read("looks.json").unwrap_or_default()
    }

    pub fn save_looks(&self, looks: &Looks) -> anyhow::Result<()> {
        self.write("looks.json", looks)
    }

    fn read<T: DeserializeOwned>(&self, name: &str) -> Option<T> {
        let p = self.dir.join(name);
        let bytes = std::fs::read(&p).ok()?;
        match serde_json::from_slice(&bytes) {
            Ok(v) => Some(v),
            Err(e) => {
                tracing::warn!("export store: ignoring unreadable {}: {e}", p.display());
                None
            }
        }
    }

    fn write<T: Serialize>(&self, name: &str, value: &T) -> anyhow::Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        let tmp = self.dir.join(format!(".{name}.tmp"));
        std::fs::write(&tmp, serde_json::to_vec_pretty(value)?)?;
        std::fs::rename(&tmp, self.dir.join(name))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::queue::Resubmit;
    use crate::session::tests::session;

    #[test]
    fn state_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::new(dir.path().join("exports"));
        let mut s = session(2);
        let mut q = JobQueue::default();
        q.submit(&mut s, 1, Resubmit::No, |_| false).unwrap();
        store.save_state(&State { session: Some(s), queue: q.clone() }).unwrap();
        let back = store.load_state();
        assert_eq!(back.queue.jobs(), q.jobs());
        assert_eq!(back.session.unwrap().jobs_for(1).len(), 1);
    }

    #[test]
    fn a_corrupt_file_reads_as_empty() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("state.json"), b"{nope").unwrap();
        let store = Store::new(dir.path());
        assert!(store.load_state().session.is_none());
        assert_eq!(store.load_prefs().output.quality, 92);
    }
}
