//! Collection export — UI side.
//!
//! The export logic is `maple-export`; this module owns the windows and the
//! one process-wide [`Manager`]: the live session, the job queue, the
//! dispatcher that runs it, and their persistence. Everything here runs on
//! the Slint thread; rendering happens on the dispatcher's worker thread.
//!
//! Lifetimes follow the design doc: the setup modal creates nothing until it
//! is confirmed; the review window edits drafts; submitted jobs belong to the
//! manager and keep running when the review window closes, for as long as
//! Maple is open. State is saved after every change that matters, so a
//! restart reconciles interrupted jobs instead of losing them.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use maple_export::queue::Resubmit;
use maple_export::looks::Looks;
use maple_export::store::{State, Store};
use maple_export::{Counts, Job, Mode, Session};
use slint::{ComponentHandle, SharedString, Timer, TimerMode};

use crate::AppWindow;

pub(crate) mod auto_model;
pub(crate) mod compare;
pub(crate) mod dispatch;
pub(crate) mod enhance;
pub(crate) mod preview;
pub(crate) mod review;
pub(crate) mod setup;

pub(crate) struct Manager {
    pub store: Store,
    pub state: State,
    /// Framing and colour per photo, carried from one export to the next.
    looks: Looks,
    pub thumbs: Option<Arc<maple_db::ThumbnailCache>>,
    dispatcher: dispatch::Dispatcher,
    ai: Option<bool>,
}

thread_local! {
    static MANAGER: RefCell<Option<Manager>> = const { RefCell::new(None) };
    static SHELL: RefCell<Option<slint::Weak<AppWindow>>> = const { RefCell::new(None) };
    static TICK: Timer = Timer::default();
}

pub(crate) fn store_dir() -> std::path::PathBuf {
    maple_state::config_dir().join("exports")
}

/// The executor the app uses: plain exports in-process, anything that
/// needs a model through the persistent enhancement worker.
struct AppExecutor {
    worker: enhance::WorkerHandle,
}

impl dispatch::Executor for AppExecutor {
    fn run(&mut self, job: &Job, progress: &mut dyn FnMut(&str)) -> Result<(), String> {
        let read = |src: &maple_export::SourceRef| -> Result<Vec<u8>, String> {
            if src.remote {
                // Relay contract: fetched into memory, never written here.
                let hash = preview::parse_hash(&src.hash).ok_or("bad hash")?;
                crate::remote::blobs().original(&hash, false).map_err(|e| e.to_string())
            } else {
                maple_export::export::read_local(src)
            }
        };
        if job.edits.enhancement.needs_worker() {
            enhance::run_job(&mut self.worker, job, &read, progress)
        } else {
            maple_export::export::run_plain(job, &read, progress)
        }
    }
}

/// Load persisted state, reconcile jobs a previous run left running, and
/// start the dispatcher. Call once at startup, on the Slint thread.
pub(crate) fn init(window: &AppWindow, thumbs: Arc<maple_db::ThumbnailCache>) {
    let store = Store::new(store_dir());
    let mut state = store.load_state();
    state.queue.reconcile(|p: &Path| p.exists());
    let dirs: BTreeSet<_> = state.queue.jobs().iter().filter_map(|j| j.destination.parent().map(Path::to_path_buf)).collect();
    for d in dirs {
        maple_export::export::clean_scratch(&d);
    }
    // Interchange files of a job the last run was in the middle of.
    let _ = std::fs::remove_dir_all(enhance::scratch_dir());
    if let Err(e) = store.save_state(&state) {
        tracing::warn!("export: could not save state: {e}");
    }
    let looks = store.load_looks();
    // Auto's model, downloaded on first use; jobs and previews look here.
    maple_export::adaint::configure(auto_model::path());
    let dispatcher = dispatch::Dispatcher::start(Box::new(AppExecutor { worker: enhance::WorkerHandle::default() }));
    MANAGER.with(|m| *m.borrow_mut() = Some(Manager { store, state, looks, thumbs: Some(thumbs), dispatcher, ai: None }));
    SHELL.with(|s| *s.borrow_mut() = Some(window.as_weak()));

    // Drain the worker's events and dispatch the next job. Cheap when idle.
    TICK.with(|t| t.start(TimerMode::Repeated, Duration::from_millis(150), tick));
    refresh_indicator();
}

fn tick() {
    let changed = MANAGER.with(|m| {
        let mut g = m.borrow_mut();
        let Some(m) = g.as_mut() else { return false };
        let polled = m.dispatcher.poll(&mut m.state.queue);
        let pumped = m.dispatcher.pump(&mut m.state.queue);
        if polled || pumped {
            m.save();
        }
        polled || pumped
    });
    if changed {
        notify();
    }
}

/// Run `f` against the manager. Panics if [`init`] has not run — every
/// caller is wired after it.
pub(crate) fn with<R>(f: impl FnOnce(&mut Manager) -> R) -> R {
    MANAGER.with(|m| f(m.borrow_mut().as_mut().expect("export::init not called")))
}

impl Manager {
    /// Persist the session and queue. Failures are logged, not fatal: the
    /// export itself is unaffected, only restart recovery would be.
    pub fn save(&mut self) {
        if let Err(e) = self.store.save_state(&self.state) {
            tracing::warn!("export: could not save state: {e}");
        }
        if let Some(s) = &self.state.session
            && self.looks.absorb(s)
            && let Err(e) = self.store.save_looks(&self.looks)
        {
            tracing::warn!("export: could not save remembered edits: {e}");
        }
    }
}

/// Whether the enhancement tooling is installed. A "yes" is remembered; a
/// "no" is asked again (a few `stat`s), so running install.sh while Maple
/// is open takes effect without a restart.
pub(crate) fn ai_available() -> bool {
    with(|m| {
        if m.ai != Some(true) {
            m.ai = Some(enhance::locate().is_some());
        }
        m.ai == Some(true)
    })
}

/// Install a confirmed session (replacing any previous one; its jobs stay
/// queued — they hold their own copies of everything they need). Photos
/// edited in an earlier export start from their remembered look
/// (interactive only). Automatic sessions submit every photo now, in
/// snapshot order.
pub(crate) fn begin(mut session: Session) {
    let automatic = session.mode == Mode::Automatic;
    with(|m| {
        // Whatever the outgoing session decided is recorded before it goes.
        if let Some(old) = &m.state.session
            && m.looks.absorb(old)
            && let Err(e) = m.store.save_looks(&m.looks)
        {
            tracing::warn!("export: could not save remembered edits: {e}");
        }
        let n = m.looks.seed(&mut session);
        if n > 0 {
            tracing::info!("export: {n} photo(s) start from the edits of an earlier export");
        }
        m.state.session = Some(session);
        if automatic {
            let s = m.state.session.as_mut().expect("just set");
            submit_all(s, &mut m.state.queue, |p| p.exists());
        }
        m.save();
    });
    review::session_changed();
    queue_changed();
    review::open(is_dark());
}

/// Automatic mode: every photo of the snapshot, once, in snapshot order.
/// A photo that already has a job is left alone, so running this twice
/// cannot duplicate an export.
pub(crate) fn submit_all(s: &mut Session, q: &mut maple_export::JobQueue, exists: impl Fn(&Path) -> bool) -> Vec<maple_export::JobId> {
    let mut ids = Vec::new();
    for i in 0..s.len() {
        match q.submit(s, i, Resubmit::No, &exists) {
            Ok(id) => ids.push(id),
            Err(e) => tracing::warn!("export: photo {i} not queued: {e}"),
        }
    }
    ids
}

fn is_dark() -> bool {
    SHELL.with(|s| s.borrow().as_ref().and_then(|w| w.upgrade()).is_some_and(|w| w.get_dark()))
}

/// Something changed the queue: dispatch, save, repaint.
pub(crate) fn queue_changed() {
    with(|m| {
        m.dispatcher.pump(&mut m.state.queue);
        m.save();
    });
    notify();
}

fn notify() {
    refresh_indicator();
    review::queue_changed();
}

/// "4 saved · 1 running · 1 queued".
pub(crate) fn queue_summary(c: Counts) -> String {
    let mut parts = Vec::new();
    for (n, what) in [(c.saved, "saved"), (c.running, "running"), (c.queued, "queued"), (c.failed, "failed")] {
        if n > 0 {
            parts.push(format!("{n} {what}"));
        }
    }
    parts.join(" · ")
}

/// The Library header's indicator: present while anything is in flight or
/// failed, empty when idle.
pub(crate) fn indicator_label(c: Counts) -> String {
    if c.active() == 0 && c.failed == 0 {
        return String::new();
    }
    let mut parts = Vec::new();
    if c.running > 0 {
        parts.push(format!("{} running", c.running));
    }
    if c.queued > 0 {
        parts.push(format!("{} queued", c.queued));
    }
    if c.failed > 0 {
        parts.push(format!("{} failed", c.failed));
    }
    format!("Export: {}", parts.join(" · "))
}

pub(crate) fn refresh_indicator() {
    let label = with(|m| indicator_label(m.state.queue.counts()));
    SHELL.with(|s| {
        if let Some(w) = s.borrow().as_ref().and_then(|w| w.upgrade()) {
            w.set_export_queue_label(SharedString::from(label));
        }
    });
}

/// Open the session's destination folder in the file manager.
pub(crate) fn open_destination() {
    let dir = with(|m| m.state.session.as_ref().map(|s| s.output.dir.clone()));
    if let Some(dir) = dir
        && let Err(e) = open::that(&dir) {
            tracing::warn!("export: could not open {}: {e}", dir.display());
        }
}

pub(crate) fn set_dark(dark: bool) {
    setup::set_dark(dark);
    review::set_dark(dark);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_say_only_what_is_happening() {
        assert_eq!(indicator_label(Counts::default()), "");
        let c = Counts { saved: 4, running: 1, queued: 2, failed: 0, cancelled: 0 };
        assert_eq!(indicator_label(c), "Export: 1 running · 2 queued");
        assert_eq!(queue_summary(c), "4 saved · 1 running · 2 queued");
        let done = Counts { saved: 4, ..Default::default() };
        assert_eq!(indicator_label(done), "");
    }

    fn photos(dir: &Path, n: usize) -> Vec<maple_export::SourceRef> {
        (0..n)
            .map(|i| {
                let img = image::RgbImage::from_fn(48, 32, |x, y| image::Rgb([x as u8 * 5, y as u8 * 7, i as u8 * 40]));
                let path = dir.join(format!("IMG_{i}.png"));
                img.save(&path).unwrap();
                maple_export::SourceRef {
                    image_id: 100 + i as i64,
                    hash: maple_export::export::hex(&maple_import::hash_bytes(&std::fs::read(&path).unwrap())),
                    path,
                    raw_path: None,
                    filename: format!("IMG_{i}.png"),
                    remote: false,
                    origin_device: None,
                    taken_at: None,
                    width: Some(48),
                    height: Some(32),
                    orientation: 1,
                }
            })
            .collect()
    }

    /// Acceptance: Automatic mode exports every member of the snapshot once,
    /// in snapshot order; and Automatic and Interactive produce the same
    /// pixels for the same settings and inputs.
    #[test]
    fn automatic_exports_every_member_once_in_order_and_matches_interactive() {
        use maple_export::{Edits, JobQueue, ScopeKind};
        let d = tempfile::tempdir().unwrap();
        let src = photos(d.path(), 5);
        let (auto_dir, inter_dir) = (d.path().join("auto"), d.path().join("inter"));
        std::fs::create_dir_all(&auto_dir).unwrap();
        std::fs::create_dir_all(&inter_dir).unwrap();
        let mut shared = Edits::default();
        shared.adjustments.brightness = 10.0;
        shared.adjustments.saturation = -15.0;
        shared.size.scale = 2.0;
        let out = |dir: &Path| maple_export::OutputSettings { dir: dir.to_path_buf(), ..Default::default() };

        let mut auto = Session::new("a", 1, "C", ScopeKind::Collection, Mode::Automatic, src.clone(), shared, out(&auto_dir));
        let mut q = JobQueue::default();
        let ids = submit_all(&mut auto, &mut q, |p| p.exists());
        assert_eq!(ids.len(), 5);
        let order: Vec<i64> = ids.iter().map(|&i| q.get(i).unwrap().source.image_id).collect();
        assert_eq!(order, vec![100, 101, 102, 103, 104], "snapshot order");
        assert!(submit_all(&mut auto, &mut q, |p| p.exists()).is_empty(), "a second pass adds nothing");
        // Dispatch order is submission order.
        let mut run = Vec::new();
        while let Some(id) = q.next_dispatchable() {
            q.start(id);
            let job = q.get(id).unwrap().clone();
            maple_export::export::run_plain(&job, &maple_export::export::read_local, &mut |_| {}).unwrap();
            q.finish(id, Ok(()));
            run.push(job.source.image_id);
        }
        assert_eq!(run, order);

        // The same photo, reviewed interactively without touching anything.
        let mut inter = Session::new("i", 1, "C", ScopeKind::Collection, Mode::Interactive, src.clone(), shared, out(&inter_dir));
        let mut q2 = JobQueue::default();
        let id = q2.submit(&mut inter, 2, maple_export::Resubmit::No, |p| p.exists()).unwrap();
        let job = q2.get(id).unwrap().clone();
        maple_export::export::run_plain(&job, &maple_export::export::read_local, &mut |_| {}).unwrap();
        let a = image::open(auto_dir.join("IMG_2.jpg")).unwrap();
        let b = image::open(inter_dir.join("IMG_2.jpg")).unwrap();
        assert_eq!(a.as_bytes(), b.as_bytes(), "both modes, same pixels");
        assert_eq!(std::fs::read_dir(&auto_dir).unwrap().count(), 5);
    }
}
