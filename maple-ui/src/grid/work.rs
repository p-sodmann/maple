//! The grid owns two independent queues: a single database reader and a
//! pool of thumbnail decoders. Superseding a generation cancels its pending
//! batches immediately, even if an old read is still blocked.

use std::sync::{Arc, Condvar, Mutex};

struct Batch<T> {
    rows: std::vec::IntoIter<T>,
    process: Arc<dyn Fn(T) + Send + Sync>,
}

struct State<T> {
    generation: u64,
    pending: Vec<Batch<T>>,
    closed: bool,
}

pub(super) struct WorkQueue<T> {
    shared: Arc<(Mutex<State<T>>, Condvar)>,
}

impl<T: Send + 'static> WorkQueue<T> {
    pub fn new(limit: usize) -> Self {
        let state = State {
            generation: 0,
            pending: Vec::new(),
            closed: false,
        };
        let shared = Arc::new((Mutex::new(state), Condvar::new()));
        for _ in 0..limit {
            let shared = shared.clone();
            std::thread::spawn(move || {
                let (lock, ready) = &*shared;
                loop {
                    let mut state = lock.lock().unwrap();
                    while state.pending.is_empty() && !state.closed {
                        state = ready.wait(state).unwrap();
                    }
                    // Start with the newest page after a long scroll. Take a
                    // single row so one slow file never holds up a whole chunk.
                    let Some(batch) = state.pending.last_mut() else {
                        return;
                    };
                    let row = batch.rows.next().unwrap();
                    let process = batch.process.clone();
                    if batch.rows.len() == 0 {
                        state.pending.pop();
                    }
                    drop(state);
                    // A panic must not permanently lose a worker.
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| process(row)))
                        .is_err()
                    {
                        tracing::warn!("Grid worker panicked");
                    }
                }
            });
        }
        Self { shared }
    }

    pub fn reset(&self, generation: u64) {
        let mut state = self.shared.0.lock().unwrap();
        state.generation = generation;
        state.pending.clear();
    }

    pub fn submit(
        &self,
        generation: u64,
        rows: Vec<T>,
        process: impl Fn(T) + Send + Sync + 'static,
    ) {
        let (lock, ready) = &*self.shared;
        let mut state = lock.lock().unwrap();
        // An obsolete DB query may finish after reset cleared its peers.
        if state.generation != generation || rows.is_empty() {
            return;
        }
        state.pending.push(Batch {
            rows: rows.into_iter(),
            process: Arc::new(process),
        });
        drop(state);
        ready.notify_all();
    }
}

pub(super) type Queries = WorkQueue<Box<dyn FnOnce() + Send>>;

impl Queries {
    /// Each page query is a batch of one. A new search or refresh resets
    /// the queue, so at most one query can wait behind a stalled reader.
    pub fn query(&self, generation: u64, read: impl FnOnce() + Send + 'static) {
        self.submit(generation, vec![Box::new(read)], |read| read());
    }
}

impl<T> Drop for WorkQueue<T> {
    fn drop(&mut self) {
        let (lock, ready) = &*self.shared;
        let mut state = lock.lock().unwrap();
        state.pending.clear();
        state.closed = true;
        ready.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    const TIMEOUT: Duration = Duration::from_secs(5);

    #[test]
    fn overlapping_batches_share_slots_and_newest_page_goes_first() {
        let queue = WorkQueue::new(2);
        let (started, observed) = mpsc::channel();
        let (release_a, a) = mpsc::channel();
        let (release_b, b) = mpsc::channel();
        let gates = [Mutex::new(a), Mutex::new(b)];
        let tx = started.clone();
        queue.submit(0, vec![0, 1, 2], move |i: usize| {
            tx.send(i).unwrap();
            if i < 2 {
                gates[i].lock().unwrap().recv_timeout(TIMEOUT).unwrap();
            }
        });
        let mut first = [
            observed.recv_timeout(TIMEOUT).unwrap(),
            observed.recv_timeout(TIMEOUT).unwrap(),
        ];
        first.sort();
        assert_eq!(first, [0, 1]);
        queue.submit(0, vec![3], move |i| started.send(i).unwrap());
        assert_eq!(
            observed.recv_timeout(Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
        release_a.send(()).unwrap();
        assert_eq!(observed.recv_timeout(TIMEOUT), Ok(3));
        assert_eq!(observed.recv_timeout(TIMEOUT), Ok(2));
        release_b.send(()).unwrap();
    }

    #[test]
    fn reset_skips_pending_and_late_work_and_does_not_wait_for_old_read() {
        let queue = WorkQueue::new(1);
        let (started, observed) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let gate = Mutex::new(gate);
        let tx = started.clone();
        queue.submit(0, vec![0, 1], move |i| {
            tx.send(i).unwrap();
            if i == 0 {
                gate.lock().unwrap().recv_timeout(TIMEOUT).unwrap();
            }
        });
        assert_eq!(observed.recv_timeout(TIMEOUT), Ok(0));
        queue.reset(1);
        let tx = started.clone();
        queue.submit(1, vec![2], move |i| tx.send(i).unwrap());
        queue.submit(0, vec![3], move |i| started.send(i).unwrap());
        release.send(()).unwrap();
        assert_eq!(observed.recv_timeout(TIMEOUT), Ok(2));
        assert_eq!(
            observed.recv_timeout(TIMEOUT),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
    }
}
