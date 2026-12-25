//! Stage settings beside their destination so readers always see a complete file.

use std::fs::{self, Permissions};
use std::io::{self, ErrorKind, Write};
use std::path::Path;
use tempfile::NamedTempFile;

use crate::DEFAULTS_TOML;

fn stage(
    path: &Path,
    contents: &str,
    permissions: Option<Permissions>,
) -> io::Result<NamedTempFile> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(dir)?;
    let mut file = NamedTempFile::new_in(dir)?;
    file.write_all(contents.as_bytes())?;
    if let Some(permissions) = permissions {
        file.as_file().set_permissions(permissions)?;
    }
    file.as_file().sync_all()?;
    Ok(file)
}

pub(super) fn read_or_seed(path: &Path) -> io::Result<String> {
    match fs::read_to_string(path) {
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        result => return result,
    }

    // Another launch may have created or edited the file since our read.
    // Always use the winner. A dangling symlink also owns its name, so
    // reopening it reports the missing target without replacing the link.
    let defaults = stage(path, DEFAULTS_TOML, None)?;
    match defaults.persist_noclobber(path) {
        Ok(_) => Ok(DEFAULTS_TOML.to_owned()),
        Err(err) if err.error.kind() == ErrorKind::AlreadyExists => fs::read_to_string(path),
        Err(err) => Err(err.error),
    }
}

pub(super) fn replace(path: &Path, contents: &str) -> io::Result<()> {
    // Renaming directly over a symlink would detach the user's settings.
    let target = match fs::canonicalize(path) {
        Ok(target) => target,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            stage(path, contents, None)?
                .persist_noclobber(path)
                .map_err(|err| err.error)?;
            return Ok(());
        }
        Err(err) => return Err(err),
    };
    let metadata = target.metadata()?;
    if !metadata.is_file() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "expected a settings file",
        ));
    }
    // A writable parent alone permits rename, even over a read-only file.
    // Check the same write access as the old in-place save without truncating.
    fs::OpenOptions::new().write(true).open(&target)?;
    stage(&target, contents, Some(metadata.permissions()))?
        .persist(&target)
        .map_err(|err| err.error)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Settings;

    #[test]
    fn unreadable_and_invalid_settings_survive_both_loaders() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.toml");
        for bytes in [b"debug = \xff".as_slice(), b"[invalid"] {
            fs::write(&path, bytes).unwrap();
            let err = Settings::try_load_from(&path).unwrap_err();
            assert!(err.to_string().contains("settings.toml"));
            assert_eq!(Settings::load_from(&path).preview_buffer_size, 21);
            assert_eq!(fs::read(&path).unwrap(), bytes);
        }
    }

    #[test]
    fn concurrent_first_launch_reads_complete_settings() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested/settings.toml");
        let barrier = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    barrier.wait();
                    assert_eq!(read_or_seed(&path).unwrap(), DEFAULTS_TOML);
                });
            }
        });
        assert_eq!(fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
    }

    #[test]
    fn a_reader_keeps_the_old_file_across_a_save() {
        use std::io::Read;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.toml");
        fs::write(&path, "preview_buffer_size = 7").unwrap();
        let mut reader = fs::File::open(&path).unwrap();
        Settings::default().save_to(&path).unwrap();
        let mut old = String::new();
        reader.read_to_string(&mut old).unwrap();
        assert_eq!(old, "preview_buffer_size = 7");
        assert_eq!(
            Settings::try_load_from(&path).unwrap().preview_buffer_size,
            21
        );
    }

    #[cfg(unix)]
    #[test]
    fn save_preserves_relative_symlink_and_target_permissions() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.toml");
        let target = dir.path().join("actual.toml");
        symlink("actual.toml", &path).unwrap();
        assert!(Settings::try_load_from(&path).is_err());
        assert!(!target.exists());
        fs::write(&target, "debug = true").unwrap();
        fs::set_permissions(&target, Permissions::from_mode(0o640)).unwrap();
        Settings::default().save_to(&path).unwrap();
        assert_eq!(fs::read_link(&path).unwrap(), Path::new("actual.toml"));
        assert!(!Settings::try_load_from(&target).unwrap().debug);
        assert_eq!(
            target.metadata().unwrap().permissions().mode() & 0o777,
            0o640
        );
    }
}
