//! Output filenames: template expansion and collision-free reservation.
//!
//! A destination is *reserved* when a job is created, not when it is
//! written, so two queued jobs for photos that share a stem (`IMG_0001.JPG`
//! from two cameras) can never both aim at `IMG_0001.jpg`. A reservation is
//! free only if it collides with nothing on disk, nothing already reserved
//! by a pending job, and no source photo — an export never overwrites an
//! original or an earlier export. Comparison is case-insensitive because
//! the destination may be on a case-insensitive filesystem (macOS, Windows,
//! most camera cards).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use crate::session::SourceRef;

/// `{name}` alone: the export keeps the original's stem.
pub const DEFAULT_TEMPLATE: &str = "{name}";

/// Tokens a template may use, for the UI's help text.
pub const TOKENS: &[(&str, &str)] = &[
    ("{name}", "original filename without extension"),
    ("{collection}", "collection name"),
    ("{index}", "position in the export, zero-padded"),
    ("{date}", "capture date, YYYY-MM-DD"),
];

/// Expand `template` for photo `index` (0-based) of `count`.
///
/// The result is sanitised into a single path component: separators and
/// characters Windows forbids become `_`, and an empty result falls back to
/// the source stem.
pub fn render_stem(template: &str, src: &SourceRef, collection: &str, index: usize, count: usize) -> String {
    let width = count.max(1).to_string().len().max(2);
    let date = src.taken_at.map(format_date).unwrap_or_else(|| "undated".to_owned());
    let raw = template
        .replace("{name}", src.stem())
        .replace("{collection}", collection)
        .replace("{index}", &format!("{:0width$}", index + 1))
        .replace("{date}", &date);
    let clean = sanitise(&raw);
    if clean.is_empty() { sanitise(src.stem()) } else { clean }
}

fn sanitise(s: &str) -> String {
    let mapped: String = s
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
            c if c.is_control() => '_',
            c => c,
        })
        .collect();
    // No leading dots (hidden files, `..`) and no trailing dots/spaces (Windows).
    mapped.trim_start_matches('.').trim_end_matches(['.', ' ']).trim().to_owned()
}

/// Civil date from Unix seconds (UTC), without a date crate.
fn format_date(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    // Howard Hinnant's days-from-civil inverse.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}")
}

fn key(p: &Path) -> String {
    p.to_string_lossy().to_lowercase()
}

/// Paths already spoken for: pending jobs' destinations and the sources.
#[derive(Debug, Default, Clone)]
pub struct Reservations {
    taken: HashSet<String>,
}

impl Reservations {
    pub fn new() -> Self {
        Self::default()
    }

    /// Mark `path` as unavailable (a pending job's destination or a source).
    pub fn hold(&mut self, path: &Path) {
        self.taken.insert(key(path));
    }

    /// Release a reservation (a cancelled job, a replaced queued export).
    pub fn release(&mut self, path: &Path) {
        self.taken.remove(&key(path));
    }

    pub fn is_held(&self, path: &Path) -> bool {
        self.taken.contains(&key(path))
    }

    /// The first free `dir/stem[-N].ext`, held before returning.
    /// `exists` reports whether a path is already on disk (injected so
    /// tests do not need a filesystem).
    pub fn reserve(&mut self, dir: &Path, stem: &str, ext: &str, exists: impl Fn(&Path) -> bool) -> PathBuf {
        let mut n = 1usize;
        loop {
            let name = if n == 1 { format!("{stem}.{ext}") } else { format!("{stem}-{n}.{ext}") };
            let p = dir.join(name);
            if !self.is_held(&p) && !exists(&p) {
                self.hold(&p);
                return p;
            }
            n += 1;
        }
    }

    /// Like [`reserve`](Self::reserve) without holding: what the setup
    /// modal shows as a preview.
    pub fn peek(&self, dir: &Path, stem: &str, ext: &str, exists: impl Fn(&Path) -> bool) -> PathBuf {
        self.clone().reserve(dir, stem, ext, exists)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::tests::src;

    #[test]
    fn duplicate_stems_get_distinct_names() {
        let mut r = Reservations::new();
        let dir = Path::new("/out");
        let a = r.reserve(dir, "IMG_0001", "jpg", |_| false);
        let b = r.reserve(dir, "IMG_0001", "jpg", |_| false);
        let c = r.reserve(dir, "img_0001", "jpg", |_| false);
        assert_eq!(a, PathBuf::from("/out/IMG_0001.jpg"));
        assert_eq!(b, PathBuf::from("/out/IMG_0001-2.jpg"));
        assert_eq!(c, PathBuf::from("/out/img_0001-3.jpg"), "case-insensitive");
    }

    #[test]
    fn existing_files_and_sources_are_never_targets() {
        let mut r = Reservations::new();
        r.hold(Path::new("/lib/IMG_0001.jpg"));
        let p = r.reserve(Path::new("/lib"), "IMG_0001", "jpg", |p| p == Path::new("/lib/IMG_0001-2.jpg"));
        assert_eq!(p, PathBuf::from("/lib/IMG_0001-3.jpg"));
    }

    #[test]
    fn release_frees_a_name() {
        let mut r = Reservations::new();
        let a = r.reserve(Path::new("/o"), "x", "png", |_| false);
        r.release(&a);
        assert_eq!(r.reserve(Path::new("/o"), "x", "png", |_| false), a);
    }

    #[test]
    fn templates_expand_and_sanitise() {
        let mut s = src(1, "IMG_2074.HEIC");
        s.taken_at = Some(1_700_000_000); // 2023-11-14
        assert_eq!(render_stem("{name}", &s, "Walk", 0, 5), "IMG_2074");
        assert_eq!(render_stem("{collection} {index}", &s, "Autumn/Walk", 6, 42), "Autumn_Walk 07");
        assert_eq!(render_stem("{date}_{name}", &s, "", 0, 1), "2023-11-14_IMG_2074");
        assert_eq!(render_stem("..", &s, "", 0, 1), "IMG_2074", "empty falls back");
        assert_eq!(render_stem("{index}", &s, "", 99, 1000), "0100");
    }

    #[test]
    fn a_dotless_or_dotfile_name_keeps_its_stem() {
        assert_eq!(src(1, "README").stem(), "README");
        assert_eq!(src(1, ".hidden").stem(), ".hidden");
    }
}
