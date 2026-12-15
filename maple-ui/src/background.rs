//! The application's background workers, owned in one place.
//!
//! `run` installs a [`Background`] once at startup. Every thread that writes
//! to the library or to user files is spawned through [`spawn`], which
//! registers it with the shared [`Workers`] set. When the event loop returns,
//! [`shutdown`] cancels what can be cancelled and waits a bounded time for
//! the rest, so an exit does not cut a copy, a move or a database write short
//! when a few seconds would let it finish.
//!
//! Short-lived reads (thumbnails, previews, detail loads) are not registered.
//! They write nothing that has to survive, and the reads that can hang are
//! bounded by `maple_import::StallLimit` instead.

use std::sync::OnceLock;
use std::time::Duration;

use maple_db::worker::{StopSignal, Waker, WorkerHandle, Workers};

/// How long exit waits for workers to finish their current item.
pub const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(10);

pub struct Background {
    pub workers: Workers,
    /// Wakes the library's single metadata filler.
    pub metadata: Waker,
}

static BACKGROUND: OnceLock<Background> = OnceLock::new();

pub fn install(background: Background) {
    if BACKGROUND.set(background).is_err() {
        tracing::warn!("background workers installed twice; keeping the first set");
    }
}

/// Ask the metadata filler for a pass, for rows inserted outside the scanner.
pub fn fill_metadata() {
    if let Some(background) = BACKGROUND.get() {
        background.metadata.wake();
    }
}

/// Spawn an owned worker. Without an installed set (unit tests), the thread
/// still runs, owned by nobody.
pub fn spawn(name: &str, body: impl FnOnce(StopSignal) + Send + 'static) -> std::io::Result<()> {
    match BACKGROUND.get() {
        Some(background) => background.workers.spawn(name, body).map(drop),
        None => {
            let signal = StopSignal::new();
            std::thread::Builder::new()
                .name(name.to_owned())
                .spawn(move || body(signal))
                .map(drop)
        }
    }
}

/// Hand an already-running worker to the shared set.
pub fn adopt(handle: WorkerHandle) {
    match BACKGROUND.get() {
        Some(background) => background.workers.adopt(handle),
        None => drop(handle),
    }
}

/// Stop every owned worker and wait up to [`SHUTDOWN_TIMEOUT`]. Call on the
/// UI thread after the event loop returns, once cancellable jobs have been
/// asked to cancel.
pub fn shutdown() {
    let Some(background) = BACKGROUND.get() else {
        return;
    };
    let running = background.workers.running();
    if !running.is_empty() {
        tracing::info!("waiting for background work: {}", running.join(", "));
    }
    let abandoned = background.workers.shutdown(SHUTDOWN_TIMEOUT);
    if !abandoned.is_empty() {
        tracing::warn!(
            "exiting with background work still running after {SHUTDOWN_TIMEOUT:?}: {}",
            abandoned.join(", ")
        );
    }
}
