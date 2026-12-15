//! Optional process-wide counts of import source reads. A read is a job
//! (e.g. retrieving and hashing a preview), not an individual system call.
//! Set MAPLE_PERF=1 before launching Maple to collect these counters.

use std::cell::Cell;
use std::sync::{Arc, LazyLock, Mutex};

pub(crate) static IMPORT: LazyLock<Option<Arc<Counters>>> =
    LazyLock::new(|| (std::env::var("MAPLE_PERF").as_deref() == Ok("1")).then(Arc::default));

#[derive(Debug, Default)]
pub struct Counters {
    counts: Mutex<Counts>,
}

#[derive(Debug, Default)]
struct Counts {
    active: usize,
    peak: usize,
    started: u64,
}

thread_local! {
    // A preview recovery job can itself fetch bytes from a USB device.
    static READING: Cell<bool> = const { Cell::new(false) };
}

impl Counters {
    pub(crate) fn measure<T>(&self, work: impl FnOnce() -> T) -> T {
        if READING.replace(true) {
            return work();
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                READING.set(false);
            }
        }
        let _reset = Reset;
        let _guard = self.start();
        work()
    }

    /// Count one job from now until the guard is dropped.
    pub fn start(&self) -> Reading<'_> {
        let mut counts = self.counts.lock().unwrap();
        counts.active += 1;
        counts.peak = counts.peak.max(counts.active);
        counts.started += 1;
        Reading(self)
    }

    /// Current outstanding jobs, peak outstanding jobs, and total jobs started.
    pub fn snapshot(&self) -> (usize, usize, u64) {
        let counts = self.counts.lock().unwrap();
        (counts.active, counts.peak, counts.started)
    }
}

#[must_use = "hold the guard for the duration of the read"]
pub struct Reading<'a>(&'a Counters);

impl Drop for Reading<'_> {
    fn drop(&mut self) {
        self.0.counts.lock().unwrap().active -= 1;
    }
}

/// Measure a synchronous source read. Nested operations on the same thread
/// count as one job. This must run on the reader, even if its caller times out.
pub fn measure<T>(work: impl FnOnce() -> T) -> T {
    match IMPORT.as_ref() {
        Some(counters) => counters.measure(work),
        None => work(),
    }
}

/// Current outstanding reads, peak outstanding reads, and total reads
/// started since launch. All zero when measurement is disabled.
pub fn snapshot() -> (usize, usize, u64) {
    IMPORT
        .as_ref()
        .map_or((0, 0, 0), |counts| counts.snapshot())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separate_guards_count_each_outstanding_job() {
        let counts = Counters::default();
        let first = counts.start();
        let second = counts.start();
        assert_eq!(counts.snapshot(), (2, 2, 2));
        drop(first);
        assert_eq!(counts.snapshot(), (1, 2, 2));
        drop(second);
        assert_eq!(counts.snapshot(), (0, 2, 2));
    }

    #[test]
    fn nested_reads_count_once_and_unwinding_releases_the_reader() {
        let counts = Counters::default();
        let result = std::panic::catch_unwind(|| {
            counts.measure(|| counts.measure(|| panic!("device disconnected")));
        });
        assert!(result.is_err());
        assert_eq!(counts.snapshot(), (0, 1, 1));
        assert_eq!(counts.measure(|| counts.snapshot()), (1, 1, 2));
        assert_eq!(counts.snapshot(), (0, 1, 2));
    }
}
