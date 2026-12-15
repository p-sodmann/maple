//! Resolve the configured library before starting anything that can write to
//! it. A temporary database would split imports, edits and sync identities.

use anyhow::Context;
use maple_db::Database;
use maple_state::Settings;

pub fn open() -> anyhow::Result<(Settings, Database)> {
    open_with_retry(Settings::try_load, |err| {
        tracing::error!("Cannot open Maple library: {err:#}");
        rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Error)
            .set_title("Maple could not open your library")
            .set_description(format!(
                "{err:#}\n\nCheck the settings file and library location. Try again?"
            ))
            .set_buttons(rfd::MessageButtons::YesNo)
            .show()
            == rfd::MessageDialogResult::Yes
    })
}

fn open_with_retry(
    load: impl Fn() -> anyhow::Result<Settings>,
    mut retry: impl FnMut(&anyhow::Error) -> bool,
) -> anyhow::Result<(Settings, Database)> {
    loop {
        let attempt = load().and_then(|settings| {
            let db = Database::open(&settings.database_path)
                .with_context(|| format!("Cannot open {}", settings.database_path.display()))?;
            // The cache creates its parent directory. If an external library
            // went offline, doing that first would present an empty tree to
            // the scanner and mark every local photo missing.
            let root = &settings.library_dir;
            let open_root = || std::fs::read_dir(root);
            match open_root() {
                Err(err) if err.kind() == std::io::ErrorKind::NotFound && db.count()? == 0 => {
                    std::fs::create_dir_all(root).and_then(|_| open_root())
                }
                result => result,
            }
            .with_context(|| format!("Cannot open library folder {}", root.display()))?;
            Ok((settings, db))
        });
        match attempt {
            Err(err) if retry(&err) => continue,
            result => return result,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refusing_retry_never_substitutes_another_database() {
        let dir = tempfile::tempdir().unwrap();
        let settings = Settings {
            database_path: dir.path().to_owned(),
            library_dir: dir.path().join("photos"),
            ..Default::default()
        };
        let result = open_with_retry(
            || Ok(settings.clone()),
            |err| {
                assert!(err.to_string().contains(dir.path().to_str().unwrap()));
                false
            },
        );
        assert!(result.is_err());
    }

    #[test]
    fn first_launch_creates_a_missing_photo_folder_for_an_empty_database() {
        let dir = tempfile::tempdir().unwrap();
        let settings = Settings {
            database_path: dir.path().join("library.db"),
            library_dir: dir.path().join("new/photos"),
            ..Default::default()
        };
        let (_, db) = open_with_retry(|| Ok(settings.clone()), |_| false).unwrap();
        assert_eq!(db.count().unwrap(), 0);
        assert!(settings.library_dir.is_dir());
    }

    #[test]
    fn existing_library_waits_for_the_photo_folder_to_come_back() {
        let dir = tempfile::tempdir().unwrap();
        let settings = Settings {
            database_path: dir.path().join("library.db"),
            library_dir: dir.path().join("photos"),
            ..Default::default()
        };
        let offline = dir.path().join("offline");
        let photo = settings.library_dir.join("one.jpg");
        std::fs::create_dir(&settings.library_dir).unwrap();
        std::fs::write(&photo, b"photo").unwrap();
        let db = Database::open(&settings.database_path).unwrap();
        db.insert_image(&photo, &[1; 32], 5).unwrap();
        let id = db.device_id().to_owned();
        drop(db);
        std::fs::rename(&settings.library_dir, &offline).unwrap();

        assert!(open_with_retry(|| Ok(settings.clone()), |_| false).is_err());
        assert!(!settings.library_dir.exists());
        let (_, reopened) = open_with_retry(
            || Ok(settings.clone()),
            |err| {
                assert!(
                    err.to_string()
                        .contains(settings.library_dir.to_str().unwrap())
                );
                std::fs::rename(&offline, &settings.library_dir).unwrap();
                true
            },
        )
        .unwrap();
        assert_eq!(reopened.device_id(), id);
        assert_eq!(reopened.local_original_count().unwrap(), 1);
        assert_eq!(std::fs::read(photo).unwrap(), b"photo");
    }

    #[test]
    fn non_directory_library_root_is_reported_even_for_an_empty_database() {
        let dir = tempfile::tempdir().unwrap();
        let settings = Settings {
            database_path: dir.path().join("library.db"),
            library_dir: dir.path().join("photos"),
            ..Default::default()
        };
        std::fs::write(&settings.library_dir, b"keep").unwrap();
        assert!(open_with_retry(|| Ok(settings.clone()), |_| false).is_err());
        assert_eq!(std::fs::read(&settings.library_dir).unwrap(), b"keep");
    }

    #[test]
    fn retry_reads_corrected_settings_before_opening() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.toml");
        std::fs::write(&path, "[invalid").unwrap();
        let desired = Settings {
            database_path: dir.path().join("chosen.db"),
            library_dir: dir.path().join("photos"),
            ..Default::default()
        };
        let mut retries = 0;
        let (settings, db) = open_with_retry(
            || Settings::try_load_from(&path),
            |_| {
                retries += 1;
                assert_eq!(retries, 1);
                assert!(!desired.database_path.exists());
                desired.save_to(&path).unwrap();
                true
            },
        )
        .unwrap();
        assert_eq!(settings.database_path, desired.database_path);
        assert!(desired.database_path.exists());
        assert_eq!(
            db.device_id(),
            Database::open(&desired.database_path).unwrap().device_id()
        );
    }
}
