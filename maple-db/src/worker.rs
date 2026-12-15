//! Background worker ownership, cancellation and the shared DB-polling loop.
//!
//! Every long-lived thread belongs to a [`WorkerHandle`]. The handle carries
//! a [`StopSignal`] the thread observes and the thread's `JoinHandle`, so the
//! owner can both ask the thread to stop and find out when it has. Dropping a
//! handle asks its thread to stop; it does not wait. To keep a worker running,
//! keep its handle, usually in a [`Workers`] set that the application shuts
//! down before it exits.
//!
//! Workers sleep on [`StopSignal::wait`] rather than `thread::sleep`, so a stop
//! interrupts an idle worker at once and a busy one at its next check. Work
//! that cannot be interrupted, such as one model inference or one file copy,
//! finishes first. [`Workers::shutdown`] therefore waits up to a deadline and
//! reports the workers that were still running at that point instead of
//! blocking exit indefinitely.

use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::Database;

#[derive(Default)]
struct Flags {
    stop: bool,
    wake: bool,
}

#[derive(Default)]
struct Signal {
    flags: Mutex<Flags>,
    changed: Condvar,
}

impl Signal {
    fn flags(&self) -> MutexGuard<'_, Flags> {
        self.flags
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Why [`StopSignal::wait`] returned.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Wake {
    Stopped,
    /// Someone asked for work through a [`Waker`].
    Woken,
    TimedOut,
}

/// What a worker thread observes. Cheap to clone.
#[derive(Clone, Default)]
pub struct StopSignal(Arc<Signal>);

impl StopSignal {
    pub fn new() -> Self {
        Self::default()
    }

    /// Ask the worker to stop. Idempotent.
    pub fn request(&self) {
        self.0.flags().stop = true;
        self.0.changed.notify_all();
    }

    pub fn is_requested(&self) -> bool {
        self.0.flags().stop
    }

    /// Sleep for up to `timeout`, returning early on a stop or a wake. A stop
    /// takes precedence over a pending wake. A wake is consumed.
    pub fn wait(&self, timeout: Duration) -> Wake {
        let deadline = Instant::now().checked_add(timeout);
        let mut flags = self.0.flags();
        loop {
            if flags.stop {
                return Wake::Stopped;
            }
            if std::mem::take(&mut flags.wake) {
                return Wake::Woken;
            }
            let remaining = match deadline {
                Some(deadline) => match deadline.checked_duration_since(Instant::now()) {
                    Some(left) if !left.is_zero() => left,
                    _ => return Wake::TimedOut,
                },
                None => Duration::from_secs(3600),
            };
            flags = self
                .0
                .changed
                .wait_timeout(flags, remaining)
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .0;
        }
    }

    pub fn waker(&self) -> Waker {
        Waker(self.0.clone())
    }
}

/// Asks a worker to run now, and can do nothing else: holding one does not
/// keep the worker alive or let the holder stop it. Cheap to clone.
#[derive(Clone)]
pub struct Waker(Arc<Signal>);

impl Waker {
    pub fn wake(&self) {
        self.0.flags().wake = true;
        self.0.changed.notify_all();
    }
}

/// Owns one background thread. Dropping the handle asks the thread to stop.
pub struct WorkerHandle {
    name: String,
    signal: StopSignal,
    thread: Option<JoinHandle<()>>,
}

impl WorkerHandle {
    /// Spawn `body` on a named thread. `body` receives the signal it must
    /// observe and should return promptly once a stop is requested.
    pub fn spawn(
        name: &str,
        body: impl FnOnce(StopSignal) + Send + 'static,
    ) -> std::io::Result<Self> {
        let signal = StopSignal::new();
        let observed = signal.clone();
        let thread = std::thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || body(observed))?;
        Ok(Self {
            name: name.to_owned(),
            signal,
            thread: Some(thread),
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Ask the thread to stop after its current item. Does not wait.
    pub fn stop(&self) {
        self.signal.request();
    }

    pub fn waker(&self) -> Waker {
        self.signal.waker()
    }

    pub fn is_finished(&self) -> bool {
        self.thread.as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// Wait for the thread to end, until `deadline`. Returns whether it did.
    /// Does not request a stop.
    pub fn join_until(&mut self, deadline: Instant) -> bool {
        while !self.is_finished() {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            tracing::warn!("{}: worker panicked", self.name);
        }
        true
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        self.signal.request();
    }
}

/// The set of workers an application owns. Cheap to clone; clones share the
/// set. Finished workers are removed whenever another is added.
#[derive(Clone, Default)]
pub struct Workers(Arc<Mutex<Vec<WorkerHandle>>>);

impl Workers {
    pub fn new() -> Self {
        Self::default()
    }

    fn handles(&self) -> MutexGuard<'_, Vec<WorkerHandle>> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Take ownership of `handle` until shutdown.
    pub fn adopt(&self, handle: WorkerHandle) {
        let mut handles = self.handles();
        handles.retain_mut(|h| !h.is_finished() || !h.join_until(Instant::now()));
        handles.push(handle);
    }

    /// Spawn and adopt a worker, returning a waker for it.
    pub fn spawn(
        &self,
        name: &str,
        body: impl FnOnce(StopSignal) + Send + 'static,
    ) -> std::io::Result<Waker> {
        let handle = WorkerHandle::spawn(name, body)?;
        let waker = handle.waker();
        self.adopt(handle);
        Ok(waker)
    }

    /// Workers that have not finished yet.
    pub fn running(&self) -> Vec<String> {
        self.handles()
            .iter()
            .filter(|h| !h.is_finished())
            .map(|h| h.name.clone())
            .collect()
    }

    /// Stop every worker, then wait up to `timeout` for all of them together.
    /// Returns the names of workers still running at the deadline. Their
    /// threads are detached and end with the process.
    pub fn shutdown(&self, timeout: Duration) -> Vec<String> {
        let mut handles = std::mem::take(&mut *self.handles());
        for handle in &handles {
            handle.stop();
        }
        let deadline = Instant::now() + timeout;
        handles.retain_mut(|handle| !handle.join_until(deadline));
        handles.iter().map(|h| h.name.clone()).collect()
    }
}

/// Spawn a background thread that polls the database for work.
///
/// - `name` — thread name (shown in logs and OS thread lists).
/// - `db` — shared database handle.
/// - `state` — mutable processor state (e.g. the AI describer or face detector).
/// - `interval` — how long to sleep when the work queue is empty.
/// - `fetch` — called with a locked `&Database` to retrieve the next batch of
///   work items.  Return an empty vec to trigger a sleep.
/// - `process` — called for each work item.  Receives `(&mut state, &Database)`
///   so it can both use the processor and write results back.
///
/// The stop signal is checked between items and interrupts the idle sleep.
pub fn spawn_db_worker<S, I, F, P>(
    name: &str,
    db: Arc<Mutex<Database>>,
    state: S,
    interval: Duration,
    fetch: F,
    process: P,
) -> WorkerHandle
where
    S: Send + 'static,
    I: Send + 'static,
    F: Fn(&Database) -> Vec<I> + Send + 'static,
    P: Fn(&mut S, &Arc<Mutex<Database>>, I) + Send + 'static,
{
    let thread_name = name.to_owned();
    WorkerHandle::spawn(name, move |stop| {
        let mut state = state;
        tracing::info!("{thread_name}: started");

        'outer: loop {
            let items = {
                let guard = crate::lock_db(&db);
                fetch(&guard)
            };

            if items.is_empty() {
                tracing::info!("{thread_name}: no pending work, sleeping");
                if stop.wait(interval) == Wake::Stopped {
                    break;
                }
                continue;
            }

            tracing::info!("{thread_name}: processing {} items", items.len());
            for item in items {
                if stop.is_requested() {
                    break 'outer;
                }
                process(&mut state, &db, item);
            }
        }

        tracing::info!("{thread_name}: stopped");
    })
    .unwrap_or_else(|e| panic!("failed to spawn {name} thread: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;

    #[test]
    fn a_stop_interrupts_an_idle_wait() {
        let workers = Workers::new();
        workers
            .spawn("idle", |stop| {
                while stop.wait(Duration::from_secs(3600)) != Wake::Stopped {}
            })
            .unwrap();
        let started = Instant::now();
        assert!(workers.shutdown(Duration::from_secs(5)).is_empty());
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(workers.running().is_empty());
    }

    #[test]
    fn a_wake_runs_one_pass_and_is_not_lost_while_busy() {
        let passes = Arc::new(AtomicUsize::new(0));
        let (tx, rx) = mpsc::channel();
        let workers = Workers::new();
        let counted = passes.clone();
        let waker = workers
            .spawn("waker", move |stop| {
                loop {
                    match stop.wait(Duration::from_secs(3600)) {
                        Wake::Stopped => return,
                        Wake::Woken => {
                            counted.fetch_add(1, Ordering::SeqCst);
                            tx.send(()).unwrap();
                        }
                        Wake::TimedOut => {}
                    }
                }
            })
            .unwrap();
        waker.wake();
        rx.recv_timeout(Duration::from_secs(5)).unwrap();
        // Several wakes before the worker looks again collapse into one pass.
        waker.wake();
        waker.wake();
        rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(rx.recv_timeout(Duration::from_millis(50)).is_err());
        assert_eq!(passes.load(Ordering::SeqCst), 2);
        assert!(workers.shutdown(Duration::from_secs(5)).is_empty());
    }

    #[test]
    fn shutdown_reports_a_worker_stuck_in_uninterruptible_work() {
        let (release, blocked) = mpsc::channel::<()>();
        let workers = Workers::new();
        workers
            .spawn("stuck", move |_stop| {
                let _ = blocked.recv();
            })
            .unwrap();
        workers
            .spawn("prompt", |stop| {
                while stop.wait(Duration::from_secs(60)) != Wake::Stopped {}
            })
            .unwrap();
        let started = Instant::now();
        assert_eq!(workers.shutdown(Duration::from_millis(100)), ["stuck"]);
        assert!(started.elapsed() < Duration::from_secs(2));
        release.send(()).unwrap();
    }

    #[test]
    fn dropping_a_handle_stops_its_worker() {
        let (tx, rx) = mpsc::channel();
        let handle = WorkerHandle::spawn("dropped", move |stop| {
            while stop.wait(Duration::from_secs(60)) != Wake::Stopped {}
            tx.send(()).unwrap();
        })
        .unwrap();
        drop(handle);
        rx.recv_timeout(Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn a_db_worker_stops_between_items() {
        let dir = tempfile::tempdir().unwrap();
        let db = Arc::new(Mutex::new(
            Database::open(&dir.path().join("l.db")).unwrap(),
        ));
        let (tx, rx) = mpsc::channel();
        let (resume, paused) = mpsc::channel::<()>();
        let paused = Mutex::new(paused);
        let mut handle = spawn_db_worker(
            "items",
            db,
            0usize,
            Duration::from_secs(3600),
            |_| vec![1, 2, 3],
            move |seen, _, _item: i32| {
                *seen += 1;
                tx.send(*seen).unwrap();
                paused.lock().unwrap().recv().unwrap();
            },
        );
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), 1);
        handle.stop();
        resume.send(()).unwrap();
        assert!(handle.join_until(Instant::now() + Duration::from_secs(5)));
        assert!(rx.try_recv().is_err(), "processed an item after the stop");
    }
}
