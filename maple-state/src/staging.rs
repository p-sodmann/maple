//! Where an attached phone or camera's **staging folder** lives.
//!
//! The import window works on folders, so a device is given one that stands
//! in for it (`maple_ui::device_source`): the phone's records
//! (`.maple_seen.bin`, `.maple_previews.bin`) sit at its root, and originals
//! are downloaded into it on demand and deleted again when the import lets go.
//!
//! It used to be `config_dir()/devices/<id>/` — and `config_dir()` is also
//! the *default library directory*, which is what a macOS install runs with.
//! So the 60-second library scanner walked straight into it, adopted every
//! staged original as a photograph, stamped it and replicated it to the peer;
//! then the staging was dropped, the files went, the row went `missing`
//! here, and `status` never replicates — the master listed thousands of
//! phantoms "held on" the Mac forever.
//!
//! Hence a **dot-prefixed** folder: every directory walk in the app already
//! skips hidden directories, so nothing that can be a library will ever
//! contain staged originals by accident. (The scanner is also told about it by
//! absolute path, for a `library_dir` set to something odd.)
//!
//! The old folder is moved, not abandoned: the phone's `.maple_seen.bin` is
//! the record of what was already imported or skipped, and losing it would
//! re-offer the whole camera roll as new — the one failure that record
//! exists to prevent.

use std::path::{Path, PathBuf};

use crate::config_dir;

/// Name of the staging parent inside `config_dir()`. Hidden on purpose.
const STAGING_DIR: &str = ".devices";
/// Where builds before the fix put it. Visible, and inside the default library.
const LEGACY_STAGING_DIR: &str = "devices";

/// The folder holding every device's staging folder.
pub fn device_staging_dir() -> PathBuf {
    config_dir().join(STAGING_DIR)
}

/// Where staging lived before it was hidden. Only for migration, the repair
/// binary, and the scanner's belt-and-braces exclusion.
pub fn legacy_device_staging_dir() -> PathBuf {
    config_dir().join(LEGACY_STAGING_DIR)
}

/// What [`migrate_device_staging`] did.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct StagingMigration {
    /// Device folders moved to the new location.
    pub moved: usize,
    /// Device folders left behind because the new location already has one
    /// by that name (a newer build already staged that device).
    pub left: usize,
}

/// Move `config_dir()/devices/*` to `config_dir()/.devices/`, once.
///
/// Safe to call on every start: with no legacy folder it does nothing.
pub fn migrate_device_staging() -> std::io::Result<StagingMigration> {
    migrate_device_staging_in(&config_dir())
}

/// [`migrate_device_staging`] against an arbitrary base, for tests.
pub fn migrate_device_staging_in(base: &Path) -> std::io::Result<StagingMigration> {
    let legacy = base.join(LEGACY_STAGING_DIR);
    let target = base.join(STAGING_DIR);
    let mut report = StagingMigration::default();
    if !legacy.is_dir() {
        return Ok(report);
    }

    // The common case is one rename of the whole folder.
    if !target.exists() {
        std::fs::rename(&legacy, &target)?;
        report.moved = std::fs::read_dir(&target)?.count();
        return Ok(report);
    }

    // Both exist: move each device across unless the new side already has it.
    // A device that has been staged under both keeps the newer folder; the
    // old one stays put for a human rather than being merged or deleted.
    for entry in std::fs::read_dir(&legacy)? {
        let entry = entry?;
        let dest = target.join(entry.file_name());
        if dest.exists() {
            tracing::warn!(
                "device staging: {} already exists; leaving {} in place",
                dest.display(),
                entry.path().display()
            );
            report.left += 1;
        } else {
            std::fs::rename(entry.path(), &dest)?;
            report.moved += 1;
        }
    }
    if report.left == 0 {
        // Empty now; a failure here only leaves an empty folder behind.
        let _ = std::fs::remove_dir(&legacy);
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(base: &Path, dir: &str, id: &str, seen: &[u8]) {
        let d = base.join(dir).join(id);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join(".maple_seen.bin"), seen).unwrap();
    }

    #[test]
    fn the_staging_dir_is_hidden() {
        // The whole fix: every directory walk skips dot-prefixed folders.
        let name = device_staging_dir();
        let name = name.file_name().and_then(|n| n.to_str()).unwrap();
        assert!(name.starts_with('.'));
    }

    #[test]
    fn the_legacy_folder_moves_and_keeps_its_records() {
        let base = tempfile::tempdir().unwrap();
        device(base.path(), "devices", "phone-a", b"seen-a");
        device(base.path(), "devices", "phone-b", b"seen-b");

        let report = migrate_device_staging_in(base.path()).unwrap();
        assert_eq!(report, StagingMigration { moved: 2, left: 0 });
        assert!(!base.path().join("devices").exists());
        assert_eq!(
            std::fs::read(base.path().join(".devices/phone-a/.maple_seen.bin")).unwrap(),
            b"seen-a"
        );

        // Idempotent.
        assert_eq!(migrate_device_staging_in(base.path()).unwrap(), StagingMigration::default());
    }

    #[test]
    fn a_device_already_staged_in_the_new_place_is_not_overwritten() {
        let base = tempfile::tempdir().unwrap();
        device(base.path(), "devices", "phone-a", b"old");
        device(base.path(), "devices", "phone-b", b"only-old");
        device(base.path(), ".devices", "phone-a", b"new");

        let report = migrate_device_staging_in(base.path()).unwrap();
        assert_eq!(report, StagingMigration { moved: 1, left: 1 });
        assert_eq!(
            std::fs::read(base.path().join(".devices/phone-a/.maple_seen.bin")).unwrap(),
            b"new"
        );
        assert!(base.path().join(".devices/phone-b/.maple_seen.bin").exists());
        assert!(base.path().join("devices/phone-a").exists(), "left for a human");
    }

    #[test]
    fn nothing_to_migrate_is_a_no_op() {
        let base = tempfile::tempdir().unwrap();
        assert_eq!(migrate_device_staging_in(base.path()).unwrap(), StagingMigration::default());
        assert!(!base.path().join(".devices").exists());
    }
}
