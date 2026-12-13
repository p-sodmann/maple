//! Setup-time checks: can the destination take files, and which sources
//! can actually be read. Nothing here creates a job; a failed check only
//! changes what the setup modal offers.

use std::path::Path;

use crate::session::SourceRef;

/// Why a destination cannot be used.
pub fn check_destination(dir: &Path, library_dir: Option<&Path>) -> Result<(), String> {
    if dir.as_os_str().is_empty() {
        return Err("Choose a destination folder.".into());
    }
    if !dir.is_dir() {
        return Err(format!("{} is not a folder.", dir.display()));
    }
    if let Some(lib) = library_dir {
        let canon = |p: &Path| p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
        if canon(dir).starts_with(canon(lib)) {
            return Err(
                "The destination is inside the library folder — Maple's scanner would import every export as a new photo. Choose another folder."
                    .into(),
            );
        }
    }
    // Probe by creating (never overwriting) a scratch file.
    let probe = dir.join(format!(".maple-export-probe-{}", std::process::id()));
    match std::fs::OpenOptions::new().write(true).create_new(true).open(&probe) {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let _ = std::fs::remove_file(&probe);
            Ok(())
        }
        Err(e) => Err(format!("Cannot write to {}: {e}", dir.display())),
    }
}

/// Why one source cannot be exported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unavailable {
    /// The display file is not on this disk.
    Missing,
    /// Held on another device and no relay to it is connected.
    Remote,
    /// Only a raw file, which Maple cannot render without substituting its
    /// embedded preview.
    RawOnly,
}

impl Unavailable {
    pub fn reason(&self) -> &'static str {
        match self {
            Self::Missing => "file missing",
            Self::Remote => "held on another device",
            Self::RawOnly => "RAW only (unsupported)",
        }
    }
}

/// Classify one source. `exists` and `is_raw` are injected (stat and
/// `maple_import::is_raw_format`); `relay` is whether a remote original can
/// be fetched right now.
pub fn source_status(
    src: &SourceRef,
    relay: bool,
    exists: impl Fn(&Path) -> bool,
    is_raw: impl Fn(&Path) -> bool,
) -> Result<(), Unavailable> {
    if is_raw(&src.path) {
        return Err(Unavailable::RawOnly);
    }
    if src.remote {
        return if relay { Ok(()) } else { Err(Unavailable::Remote) };
    }
    if exists(&src.path) { Ok(()) } else { Err(Unavailable::Missing) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::tests::src;

    #[test]
    fn an_empty_or_missing_destination_is_refused() {
        assert!(check_destination(Path::new(""), None).is_err());
        assert!(check_destination(Path::new("/definitely/not/here"), None).is_err());
    }

    #[test]
    fn a_writable_folder_passes_and_leaves_nothing_behind() {
        let d = tempfile::tempdir().unwrap();
        check_destination(d.path(), None).unwrap();
        assert_eq!(std::fs::read_dir(d.path()).unwrap().count(), 0);
    }

    #[test]
    fn the_library_folder_is_refused() {
        let d = tempfile::tempdir().unwrap();
        let sub = d.path().join("2024");
        std::fs::create_dir(&sub).unwrap();
        assert!(check_destination(&sub, Some(d.path())).unwrap_err().contains("library"));
    }

    #[cfg(unix)]
    #[test]
    fn an_unwritable_folder_is_refused() {
        use std::os::unix::fs::PermissionsExt;
        let d = tempfile::tempdir().unwrap();
        std::fs::set_permissions(d.path(), std::fs::Permissions::from_mode(0o555)).unwrap();
        let r = check_destination(d.path(), None);
        std::fs::set_permissions(d.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
        // Root ignores permission bits; only assert when the probe could fail.
        if running_as_root() {
            return;
        }
        assert!(r.unwrap_err().contains("Cannot write"));
    }

    fn running_as_root() -> bool {
        std::env::var("USER").map(|u| u == "root").unwrap_or(false)
    }

    #[test]
    fn sources_are_classified() {
        let local = src(1, "a.jpg");
        assert_eq!(source_status(&local, false, |_| true, |_| false), Ok(()));
        assert_eq!(source_status(&local, false, |_| false, |_| false), Err(Unavailable::Missing));
        let mut remote = src(2, "b.jpg");
        remote.remote = true;
        assert_eq!(source_status(&remote, false, |_| false, |_| false), Err(Unavailable::Remote));
        assert_eq!(source_status(&remote, true, |_| false, |_| false), Ok(()));
        assert_eq!(source_status(&local, true, |_| true, |_| true), Err(Unavailable::RawOnly));
    }
}
