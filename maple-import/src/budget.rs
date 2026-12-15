//! Reads that can be walked away from, with a bound on how many are left behind.
//!
//! A thread blocked on a card that has stopped answering cannot be cancelled,
//! only outlived: the caller stops waiting after its budget and the thread
//! finishes, or does not, on its own. Done naively, every timeout costs one
//! more blocked thread. A card that stalls on every file then accumulates a
//! thread per photo, and each new read waits its full budget behind a bus that
//! is already wedged.
//!
//! [`StallLimit`] counts the threads still running against one medium,
//! whether or not anyone is still waiting for them. At the limit a read is not
//! attempted at all and reports [`Budgeted::Saturated`] at once. A thread that
//! eventually returns frees its slot, so a medium that recovers is read again.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::Duration;

/// Outstanding reads allowed per medium. The import reads one file at a time,
/// so anything past the first few is a read nobody is waiting for any more.
pub const DEFAULT_STALL_LIMIT: usize = 4;

/// The result of [`StallLimit::run`].
#[derive(Debug, PartialEq, Eq)]
pub enum Budgeted<T> {
    Done(T),
    /// The work was started but did not finish within the budget. Its thread
    /// is still running and still counts against the limit.
    TimedOut,
    /// The work was never started, because the medium already has the limit's
    /// worth of reads outstanding.
    Saturated,
}

impl<T> Budgeted<T> {
    pub fn done(self) -> Option<T> {
        match self {
            Budgeted::Done(value) => Some(value),
            Budgeted::TimedOut | Budgeted::Saturated => None,
        }
    }
}

/// A bound on threads outstanding against one medium. Cheap to clone; clones
/// share the count.
#[derive(Clone, Debug)]
pub struct StallLimit {
    outstanding: Arc<AtomicUsize>,
    limit: usize,
    metrics: Option<Arc<crate::read_metrics::Counters>>,
}

impl StallLimit {
    pub fn new(limit: usize) -> Self {
        Self {
            outstanding: Arc::new(AtomicUsize::new(0)),
            limit: limit.max(1),
            metrics: None,
        }
    }

    /// The process-wide limit for the medium at `root`.
    ///
    /// Shared by every reader of that medium, so the scan, preview recovery
    /// and a second scan of the same card all see the threads the first one
    /// left behind.
    pub fn for_medium(root: &Path) -> Self {
        static MEDIA: OnceLock<Mutex<HashMap<PathBuf, StallLimit>>> = OnceLock::new();
        let mut media = MEDIA
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        media
            .entry(root.to_path_buf())
            .or_insert_with(|| StallLimit {
                metrics: crate::read_metrics::IMPORT.clone(),
                ..Self::new(DEFAULT_STALL_LIMIT)
            })
            .clone()
    }

    /// Threads currently running against this medium.
    pub fn outstanding(&self) -> usize {
        self.outstanding.load(Ordering::Acquire)
    }

    /// Run `work` on its own thread and wait for it at most `budget`.
    pub fn run<T: Send + 'static>(
        &self,
        budget: Duration,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> Budgeted<T> {
        let Some(slot) = self.reserve() else {
            return Budgeted::Saturated;
        };
        let (tx, rx) = mpsc::channel();
        let metrics = self.metrics.clone();
        let spawned = std::thread::Builder::new()
            .name("maple-medium-read".into())
            .spawn(move || {
                // Released when the thread ends, however it ends, so a panic
                // in a decoder cannot leak a slot.
                let _slot = slot;
                let result = match metrics {
                    Some(counts) => counts.measure(work),
                    None => work(),
                };
                let _ = tx.send(result);
            });
        if spawned.is_err() {
            return Budgeted::Saturated;
        }
        match rx.recv_timeout(budget) {
            Ok(value) => Budgeted::Done(value),
            Err(_) => Budgeted::TimedOut,
        }
    }

    fn reserve(&self) -> Option<Slot> {
        self.outstanding
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < self.limit).then_some(n + 1)
            })
            .ok()?;
        Some(Slot(self.outstanding.clone()))
    }
}

struct Slot(Arc<AtomicUsize>);

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn wait_for(limit: &StallLimit, outstanding: usize) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while limit.outstanding() != outstanding {
            assert!(
                Instant::now() < deadline,
                "still {} outstanding",
                limit.outstanding()
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn repeated_stalls_stop_spawning_and_fail_fast() {
        let limit = StallLimit::new(2);
        let (release, wedged) = mpsc::channel::<()>();
        let wedged = Arc::new(Mutex::new(wedged));
        let stall = || {
            let wedged = wedged.clone();
            move || {
                let _ = wedged.lock().unwrap().recv();
            }
        };

        // The first two reads are attempted and abandoned.
        assert_eq!(
            limit.run(Duration::from_millis(20), stall()),
            Budgeted::TimedOut
        );
        assert_eq!(
            limit.run(Duration::from_millis(20), stall()),
            Budgeted::TimedOut
        );
        assert_eq!(limit.outstanding(), 2);

        // Every further read is refused without waiting its budget.
        let started = Instant::now();
        for _ in 0..50 {
            assert_eq!(
                limit.run(Duration::from_secs(10), || 1),
                Budgeted::Saturated
            );
        }
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(limit.outstanding(), 2);

        // The medium answers again. Both threads end and the slots return.
        release.send(()).unwrap();
        release.send(()).unwrap();
        wait_for(&limit, 0);
        assert_eq!(limit.run(Duration::from_secs(5), || 7), Budgeted::Done(7));
        wait_for(&limit, 0);
    }

    #[test]
    fn metrics_follow_the_read_past_timeout_and_ignore_refused_jobs() {
        let counts = Arc::new(crate::read_metrics::Counters::default());
        let limit = StallLimit {
            metrics: Some(counts.clone()),
            ..StallLimit::new(1)
        };
        let (ready, started) = mpsc::channel();
        let (release, stalled) = mpsc::channel();
        assert_eq!(
            limit.run(Duration::ZERO, move || {
                ready.send(()).unwrap();
                stalled.recv().unwrap();
            }),
            Budgeted::TimedOut
        );
        started.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(limit.run(Duration::ZERO, || ()), Budgeted::Saturated);
        assert_eq!(counts.snapshot(), (1, 1, 1));
        assert_eq!(counts.measure(|| counts.snapshot()), (2, 2, 2));
        release.send(()).unwrap();
        wait_for(&limit, 0);
        assert_eq!(counts.snapshot(), (0, 2, 2));
    }

    #[test]
    fn a_panicking_read_returns_its_slot() {
        let limit = StallLimit::new(1);
        assert_eq!(
            limit.run(Duration::from_secs(5), || -> u8 { panic!("decoder bug") }),
            Budgeted::TimedOut
        );
        wait_for(&limit, 0);
        assert_eq!(limit.run(Duration::from_secs(5), || 3), Budgeted::Done(3));
    }

    #[test]
    fn media_are_counted_separately_and_shared_by_root() {
        let a = StallLimit::for_medium(Path::new("/test-budget/card-a"));
        let again = StallLimit::for_medium(Path::new("/test-budget/card-a"));
        let b = StallLimit::for_medium(Path::new("/test-budget/card-b"));
        let (release, wedged) = mpsc::channel::<()>();
        assert_eq!(
            a.run(Duration::from_millis(10), move || {
                let _ = wedged.recv();
            }),
            Budgeted::TimedOut
        );
        assert_eq!(again.outstanding(), 1);
        assert_eq!(b.outstanding(), 0);
        release.send(()).unwrap();
        wait_for(&again, 0);
    }
}
