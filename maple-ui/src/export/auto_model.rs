//! Getting the Auto model when it is first wanted.
//!
//! The AdaInt weights are not shipped (see `maple_export::adaint`): the first
//! click on **Auto** runs `scripts/adaint/fetch_model.py`, which downloads the
//! checkpoint from a pinned commit, checks its SHA-256 and converts it with
//! the Python standard library alone — no venv, so this works without the AI
//! enhancement tooling. The result lands in `config_dir()/models`, where
//! `adaint::installed` finds it on its next call; nothing needs restarting.

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::process::Command;

use maple_export::adaint;

const SCRIPT: &str = "fetch_model.py";

thread_local! {
    /// A fetch is running (UI thread only): a second click must not start another.
    static FETCHING: Cell<bool> = const { Cell::new(false) };
}

/// Where the model belongs: `config_dir()/models/adaint-fivek-srgb.bin`.
pub(crate) fn path() -> PathBuf {
    maple_state::config_dir().join("models").join(adaint::MODEL_FILE)
}

/// The fetch script: `MAPLE_ADAINT_SCRIPT`, the checkout this binary was
/// built from, beside the executable, or a macOS bundle's Resources.
fn locate_script() -> Option<PathBuf> {
    let mut c: Vec<PathBuf> = Vec::new();
    if let Some(p) = std::env::var_os("MAPLE_ADAINT_SCRIPT") {
        c.push(PathBuf::from(p));
    }
    c.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../scripts/adaint").join(SCRIPT));
    if let Ok(exe) = std::env::current_exe()
        && let Some(d) = exe.parent() {
            c.push(d.join("adaint").join(SCRIPT));
            c.push(d.join("../Resources/adaint").join(SCRIPT));
        }
    c.into_iter().find(|p| p.is_file())
}

/// A Python 3 on PATH. Only the standard library is needed.
fn python() -> Option<&'static str> {
    ["python3", "python"].into_iter().find(|p| {
        Command::new(p)
            .args(["-c", "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)"])
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

/// Whether a fetch is under way.
pub(crate) fn fetching() -> bool {
    FETCHING.with(Cell::get)
}

/// Download the model on a background thread, then call `done` back on the
/// UI thread. Call from the UI thread; a call while one is running is ignored.
pub(crate) fn fetch(done: impl FnOnce(Result<(), String>) + Send + 'static) {
    if fetching() {
        return;
    }
    FETCHING.with(|f| f.set(true));
    let out = path();
    std::thread::spawn(move || {
        let result = run(&out);
        if let Err(e) = &result {
            tracing::warn!("auto model: {e}");
        }
        let _ = slint::invoke_from_event_loop(move || {
            FETCHING.with(|f| f.set(false));
            done(result);
        });
    });
}

fn run(out: &Path) -> Result<(), String> {
    let script = locate_script().ok_or("cannot find scripts/adaint/fetch_model.py to download the Auto model")?;
    run_script(&script, out)
}

fn run_script(script: &Path, out: &Path) -> Result<(), String> {
    let manual = format!("python3 \"{}\" --out \"{}\"", script.display(), out.display());
    let py = python().ok_or_else(|| format!("downloading the Auto model needs Python 3; install it, or run elsewhere:  {manual}"))?;
    let o = Command::new(py)
        .arg("-I")
        .arg(script)
        .arg("--out")
        .arg(out)
        .output()
        .map_err(|e| format!("cannot run {py}: {e}"))?;
    if o.status.success() && out.is_file() {
        tracing::info!("auto model installed at {}", out.display());
        return Ok(());
    }
    let err = String::from_utf8_lossy(&o.stderr);
    let last = err.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("no output");
    Err(format!("could not download the Auto model ({last}). To retry by hand:  {manual}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_script_and_an_interpreter_are_found_in_a_checkout() {
        let s = locate_script().expect("scripts/adaint/fetch_model.py from the checkout");
        assert!(s.ends_with(SCRIPT));
        assert!(python().is_some(), "a Python 3 on PATH");
    }

    #[test]
    fn a_failed_fetch_reports_why_and_how_to_retry_by_hand() {
        let d = tempfile::tempdir().unwrap();
        let script = d.path().join(SCRIPT);
        std::fs::write(&script, "import sys\nprint('error: no network', file=sys.stderr)\nsys.exit(1)\n").unwrap();
        let err = run_script(&script, &d.path().join(adaint::MODEL_FILE)).unwrap_err();
        assert!(err.contains("error: no network") && err.contains("--out"), "{err}");
    }
}
