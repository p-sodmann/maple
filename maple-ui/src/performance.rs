//! Optional event-loop and read diagnostics for the interactive baseline.
//! Keep only one reporting interval of samples, even during a long session.

use maple_import::read_metrics::{self, Counters, Reading};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

static LIBRARY: LazyLock<Option<Counters>> =
    LazyLock::new(|| (std::env::var("MAPLE_PERF").as_deref() == Ok("1")).then(Counters::default));

pub fn track_read() -> Option<Reading<'static>> {
    LIBRARY.as_ref().map(Counters::start)
}

const TICK: Duration = Duration::from_millis(16);
const INTERVAL: Duration = Duration::from_secs(5);

/// A late timer measures UI thread availability, including rendering and
/// scheduling delays. One long stall contributes one sample, even if it
/// prevented several ticks.
pub fn start() -> Option<slint::Timer> {
    let library = LIBRARY.as_ref()?;
    let timer = slint::Timer::default();
    let mut previous = Instant::now();
    let mut since = previous;
    let mut samples = Vec::new();
    timer.start(slint::TimerMode::Repeated, TICK, move || {
        let now = Instant::now();
        samples.push((now - previous).saturating_sub(TICK).as_micros() as u64);
        previous = now;
        if now - since < INTERVAL {
            return;
        }
        let [p50, p99, max] = delays(&mut samples);
        let (library_active, library_peak, library_started) = library.snapshot();
        let (import_active, import_peak, import_started) = read_metrics::snapshot();
        tracing::info!(
            target: "maple::perf",
            interval_ms = (now - since).as_millis() as u64,
            ticks = samples.len(),
            late_p50_us = p50, late_p99_us = p99, late_max_us = max,
            library_active, library_peak, library_started,
            import_active, import_peak, import_started,
            rss_kib = resident_memory(),
            "UI performance"
        );
        samples.clear();
        since = now;
    });
    Some(timer)
}

// Nearest ranks for a nonempty interval.
fn delays(samples: &mut [u64]) -> [u64; 3] {
    samples.sort_unstable();
    [50, 99, 100].map(|p| samples[(p * samples.len()).div_ceil(100) - 1])
}

fn resident_memory() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let rss = status
            .lines()
            .find_map(|line| line.strip_prefix("VmRSS:"))?;
        rss.split_whitespace().next()?.parse().ok()
    }
    #[cfg(not(target_os = "linux"))]
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_ranks_keep_a_single_long_stall_visible() {
        assert_eq!(delays(&mut [50_000]), [50_000; 3]);
        let mut samples: Vec<_> = (1..=99).rev().collect();
        samples.insert(0, 50_000);
        assert_eq!(delays(&mut samples), [50, 99, 50_000]);
    }
}
