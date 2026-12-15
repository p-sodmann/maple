//! Recursive image file scanner.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Context;

use crate::image_source::is_raw_format;

/// Supported image file extensions.
///
/// `heic`/`heif` is what an iPhone shoots by default; `hif` is the same
/// container as written by Fujifilm and Canon bodies in HEIF mode. All
/// three are display formats, not raws: a `.HIF` beside a `.RAF` groups
/// the way a `.JPG` does. A Live Photo's `.MOV` and an edit's `.AAE`
/// sidecar are deliberately absent — neither is a photograph.
const IMAGE_EXTENSIONS: &[&str] =
    &["jpg", "jpeg", "png", "heic", "heif", "hif", "raf", "cr2", "cr3"];

/// Directory names that are always skipped on every platform, regardless of
/// the dotfile convention. Covers macOS zip artifacts and Windows system dirs.
const ALWAYS_EXCLUDED_DIRS: &[&str] = &[
    "__MACOSX",                 // macOS zip-tool metadata directory
    "System Volume Information", // Windows system, requires elevation
    "$Recycle.Bin",             // Windows recycle bin
    "RECYCLER",                 // Windows XP recycle bin
];

/// Returns true if the directory entry should be treated as hidden.
///
/// On all platforms: names starting with `.` are hidden (Unix convention,
/// also covers macOS `._` resource forks at the dir level).
/// On Windows additionally: the `FILE_ATTRIBUTE_HIDDEN` bit (0x2) is checked
/// via `std::os::windows::fs::MetadataExt`.
fn is_hidden_entry(entry: &std::fs::DirEntry) -> std::io::Result<bool> {
    let name_hidden = entry
        .path()
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with('.'));
    if name_hidden {
        return Ok(true);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_HIDDEN: u32 = 0x2;
        if entry.metadata()?.file_attributes() & FILE_ATTRIBUTE_HIDDEN != 0 {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Metadata about a discovered image file.
#[derive(Debug, Clone)]
pub struct ImageFile {
    /// Absolute path to the image.
    pub path: PathBuf,
    /// File size in bytes.
    pub size: u64,
}

/// A group of image files that share the same stem (filename without
/// extension) in the same directory — e.g. `DSCF3883.JPG` + `DSCF3883.RAF`.
///
/// The `display` file is the one shown in the browser (prefers standard
/// formats over raw).  `companions` holds the other files in the group.
#[derive(Debug, Clone)]
pub struct ImageGroup {
    /// The file to display (preview/thumbnail).  Prefers JPG/PNG over RAW.
    pub display: ImageFile,
    /// Other files in the group (e.g. the RAF when display is JPG).
    pub companions: Vec<ImageFile>,
}

/// What to include when copying a selected image group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CopyMode {
    /// Copy all files in the group (display + companions).  Default.
    #[default]
    All,
    /// Copy only the raw file(s).  Falls back to display if no raw companion.
    RawOnly,
    /// Copy only the display file (JPG/PNG).
    DisplayOnly,
}

impl ImageGroup {
    /// Return the list of paths to copy based on the given [`CopyMode`].
    pub fn paths_for_copy(&self, mode: CopyMode) -> Vec<PathBuf> {
        match mode {
            CopyMode::All => {
                let mut paths = vec![self.display.path.clone()];
                paths.extend(self.companions.iter().map(|c| c.path.clone()));
                paths
            }
            CopyMode::RawOnly => {
                let raws: Vec<PathBuf> = self
                    .companions
                    .iter()
                    .filter(|c| is_raw_format(&c.path))
                    .map(|c| c.path.clone())
                    .collect();
                if raws.is_empty() {
                    // No raw companion — only copy display if it is itself raw.
                    if is_raw_format(&self.display.path) {
                        vec![self.display.path.clone()]
                    } else {
                        vec![]
                    }
                } else {
                    raws
                }
            }
            CopyMode::DisplayOnly => vec![self.display.path.clone()],
        }
    }
}

/// Recursively scan `root` for image files.
///
/// Returns a sorted list of discovered images.
pub fn scan_images(root: &Path) -> anyhow::Result<Vec<ImageFile>> {
    anyhow::ensure!(root.is_dir(), "{} is not a directory", root.display());
    let mut results = Vec::new();
    Scan::Import.walk(root, &mut results, &|dir| std::fs::read_dir(dir))?;
    results.sort_by(|a, b| a.path.cmp(&b.path));
    tracing::info!("Scanned {} images in {}", results.len(), root.display());
    Ok(results)
}

/// Scan `root` and group files that share the same stem in the same directory.
///
/// For each group the preferred display file is a standard format (JPG/PNG);
/// raw files become companions.  Groups are sorted by display path.
pub fn scan_grouped(root: &Path) -> anyhow::Result<Vec<ImageGroup>> {
    Scan::Import.grouped(root)
}

/// Like [`scan_grouped`] but skips any subdirectory whose name exactly matches
/// one of `excluded_names`.
///
/// Use this when scanning a library directory that contains application-internal
/// subdirectories (e.g. `aligned_faces`, `.thumbcache`) that should not be
/// treated as user photos. Library reconciliation needs a complete snapshot,
/// so any unreadable folder or file metadata aborts the whole listing.
pub fn scan_grouped_excluding(
    root: &Path,
    excluded_names: &[&str],
) -> anyhow::Result<Vec<ImageGroup>> {
    Scan::Library(excluded_names).grouped(root)
}

/// Group already-listed files the way [`scan_grouped`] groups a directory:
/// same directory and same lowercased stem make one photo, a standard
/// format is preferred as its display file, and groups come back sorted by
/// display path.
///
/// For a listing that did not come from walking a directory — an attached
/// phone's catalog — which must still group *exactly* as a scan of the same
/// files on disk would, or the library scanner would later disagree about
/// what is a companion of what.
pub fn group_files(mut files: Vec<ImageFile>) -> Vec<ImageGroup> {
    files.sort_by(|a, b| a.path.cmp(&b.path));

    // Key = (parent_dir, stem_lowercase).  BTreeMap keeps insertion order stable.
    let mut groups: BTreeMap<(PathBuf, String), Vec<ImageFile>> = BTreeMap::new();

    for f in files {
        let parent = f.path.parent().unwrap_or(Path::new("")).to_path_buf();
        let stem = f
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        groups.entry((parent, stem)).or_default().push(f);
    }

    let mut result: Vec<ImageGroup> = groups
        .into_values()
        .map(|mut members| {
            // Prefer a standard (non-raw) file as the display image.
            let display_idx = members
                .iter()
                .position(|f| !is_raw_format(&f.path))
                .unwrap_or(0);
            let display = members.remove(display_idx);
            ImageGroup {
                display,
                companions: members,
            }
        })
        .collect();

    result.sort_by(|a, b| a.display.path.cmp(&b.display.path));
    tracing::info!(
        "Grouped into {} entries ({} with companions)",
        result.len(),
        result.iter().filter(|g| !g.companions.is_empty()).count()
    );
    result
}

enum Scan<'a> {
    /// An import browser can still offer photos in readable folders.
    Import,
    /// Missing entries are treated as deleted files by reconciliation.
    Library(&'a [&'a str]),
}

impl Scan<'_> {
    fn grouped(&self, root: &Path) -> anyhow::Result<Vec<ImageGroup>> {
        let mut files = Vec::new();
        self.walk(root, &mut files, &|dir| std::fs::read_dir(dir))?;
        tracing::info!("Scanned {} images in {}", files.len(), root.display());
        Ok(group_files(files))
    }

    fn metadata<T: Default>(&self, path: &Path, result: std::io::Result<T>) -> anyhow::Result<T> {
        match self {
            Self::Import => Ok(result.unwrap_or_default()),
            Self::Library(_) => result.with_context(|| format!("reading metadata for {}", path.display())),
        }
    }

    fn walk(
        &self,
        dir: &Path,
        out: &mut Vec<ImageFile>,
        open: &impl Fn(&Path) -> std::io::Result<std::fs::ReadDir>,
    ) -> anyhow::Result<()> {
        let entries = match open(dir) {
            Err(e) if matches!(self, Self::Import) => {
                tracing::warn!("Cannot read {}: {}", dir.display(), e);
                return Ok(());
            }
            result => result.with_context(|| format!("opening directory {}", dir.display()))?,
        };

        for entry in entries {
            let entry = entry.with_context(|| format!("listing directory {}", dir.display()))?;
            let path = entry.path();
            let ft = entry.file_type().with_context(|| format!("checking type of {}", path.display()))?;

            if ft.is_dir() {
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if ALWAYS_EXCLUDED_DIRS.contains(&name)
                    || matches!(self, Self::Library(names) if names.contains(&name))
                    || self.metadata(&path, is_hidden_entry(&entry))?
                {
                    continue;
                }
                self.walk(&path, out, open)?;
            } else if ft.is_file() && is_image(&path) && !self.metadata(&path, is_hidden_entry(&entry))? {
                let size = self.metadata(&path, entry.metadata().map(|m| m.len()))?;
                out.push(ImageFile { path, size });
            }
        }

        Ok(())
    }
}

/// Whether a scan would pick `path` up as a photo: a supported extension
/// and not a dotfile.
pub fn is_supported_image(path: &Path) -> bool {
    is_image(path)
}

fn is_image(path: &Path) -> bool {
    // Skip macOS resource forks (._*) and other dotfiles.
    let dominated_by_dot = path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with('.'));
    if dominated_by_dot {
        return false;
    }

    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| IMAGE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn test_is_image() {
        assert!(is_image(Path::new("photo.jpg")));
        assert!(is_image(Path::new("photo.JPG")));
        assert!(is_image(Path::new("photo.jpeg")));
        assert!(is_image(Path::new("photo.png")));
        assert!(is_image(Path::new("photo.raf")));
        assert!(is_image(Path::new("photo.RAF")));
        assert!(is_image(Path::new("IMG_0001.HEIC")));
        assert!(is_image(Path::new("IMG_0001.heif")));
        assert!(is_image(Path::new("DSCF0001.HIF")));
        assert!(!is_image(Path::new("IMG_0001.MOV")));
        assert!(!is_image(Path::new("IMG_0001.AAE")));
        assert!(!is_image(Path::new("photo.gif")));
        assert!(!is_image(Path::new("readme.txt")));
        // macOS resource forks
        assert!(!is_image(Path::new("._DSCF3883.JPG")));
        assert!(!is_image(Path::new(".hidden.jpg")));
    }

    #[test]
    fn scan_finds_images_recursively() {
        let dir = tempfile::tempdir().unwrap();
        // root level
        fs::write(dir.path().join("a.jpg"), b"fake").unwrap();
        fs::write(dir.path().join("b.png"), b"fake").unwrap();
        fs::write(dir.path().join("notes.txt"), b"not an image").unwrap();
        // nested
        let sub = dir.path().join("sub");
        fs::create_dir(&sub).unwrap();
        fs::write(sub.join("c.jpeg"), b"fake").unwrap();

        let images = scan_images(dir.path()).unwrap();
        let names: Vec<&str> = images
            .iter()
            .map(|i| i.path.file_name().unwrap().to_str().unwrap())
            .collect();
        assert_eq!(names, &["a.jpg", "b.png", "c.jpeg"]);
    }

    #[test]
    fn scan_empty_dir_returns_empty_vec() {
        let dir = tempfile::tempdir().unwrap();
        let images = scan_images(dir.path()).unwrap();
        assert!(images.is_empty());
    }

    #[test]
    fn scan_non_dir_returns_error() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let result = scan_images(file.path());
        assert!(result.is_err());
    }

    #[test]
    fn unreadable_subfolder_aborts_only_the_library_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let blocked = dir.path().join("blocked");
        let photo = dir.path().join("new.jpg");
        fs::create_dir(&blocked).unwrap();
        fs::write(&photo, b"photo").unwrap();
        // Inject the failure so the test works even with elevated privileges.
        let open = |path: &Path| {
            if path == blocked {
                Err(std::io::ErrorKind::PermissionDenied.into())
            } else {
                fs::read_dir(path)
            }
        };
        let mut files = Vec::new();
        let error = Scan::Library(&[]).walk(dir.path(), &mut files, &open).unwrap_err();
        assert!(error.to_string().contains("blocked"));

        for scan in [Scan::Import, Scan::Library(&["blocked"])] {
            let mut files = Vec::new();
            scan.walk(dir.path(), &mut files, &open).unwrap();
            assert_eq!(files.len(), 1);
            assert_eq!(files[0].path, photo);
        }
    }

    #[test]
    fn library_scan_does_not_invent_zero_size_on_metadata_failure() {
        let failed = || Err::<u64, _>(std::io::ErrorKind::NotFound.into());
        let path = Path::new("gone.jpg");
        assert!(Scan::Library(&[]).metadata(path, failed()).is_err());
        assert_eq!(Scan::Import.metadata(path, failed()).unwrap(), 0);
    }

    #[test]
    fn scan_records_file_size() {
        let dir = tempfile::tempdir().unwrap();
        let data = b"hello world jpeg";
        fs::write(dir.path().join("photo.jpg"), data).unwrap();

        let images = scan_images(dir.path()).unwrap();
        assert_eq!(images.len(), 1);
        assert_eq!(images[0].size, data.len() as u64);
    }

    #[test]
    fn scan_grouped_pairs_jpg_and_raf() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("DSCF0001.JPG"), b"jpg").unwrap();
        fs::write(dir.path().join("DSCF0001.RAF"), b"raf").unwrap();
        fs::write(dir.path().join("DSCF0002.JPG"), b"solo").unwrap();

        let groups = scan_grouped(dir.path()).unwrap();
        assert_eq!(groups.len(), 2);

        // First group: DSCF0001 — display is JPG, companion is RAF.
        let g = &groups[0];
        assert!(g.display.path.to_str().unwrap().contains("DSCF0001.JPG"));
        assert_eq!(g.companions.len(), 1);
        assert!(g.companions[0].path.to_str().unwrap().contains("DSCF0001.RAF"));

        // Second group: DSCF0002 — solo JPG, no companions.
        assert!(groups[1].companions.is_empty());
    }

    /// What an iPhone's DCIM folder (or an Image Capture export) looks like:
    /// a Live Photo's still beside its clip, and an edit's sidecar.
    #[test]
    fn scan_grouped_iphone_folder() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("IMG_0001.HEIC"), b"heic").unwrap();
        fs::write(dir.path().join("IMG_0001.MOV"), b"live photo clip").unwrap();
        fs::write(dir.path().join("IMG_0002.HEIC"), b"heic").unwrap();
        fs::write(dir.path().join("IMG_0002.AAE"), b"<plist/>").unwrap();
        fs::write(dir.path().join("IMG_0003.JPG"), b"most compatible").unwrap();

        let groups = scan_grouped(dir.path()).unwrap();
        let names: Vec<_> = groups
            .iter()
            .map(|g| g.display.path.file_name().unwrap().to_str().unwrap().to_owned())
            .collect();
        assert_eq!(names, ["IMG_0001.HEIC", "IMG_0002.HEIC", "IMG_0003.JPG"]);
        assert!(groups.iter().all(|g| g.companions.is_empty()));
    }

    /// A Fujifilm body in HEIF + RAW mode: the `.HIF` is the display file
    /// and the `.RAF` its companion, exactly as with `.JPG`.
    #[test]
    fn scan_grouped_pairs_hif_and_raf() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("DSCF0001.RAF"), b"raf").unwrap();
        fs::write(dir.path().join("DSCF0001.HIF"), b"hif").unwrap();

        let groups = scan_grouped(dir.path()).unwrap();
        assert_eq!(groups.len(), 1);
        assert!(groups[0].display.path.ends_with("DSCF0001.HIF"));
        assert_eq!(groups[0].companions.len(), 1);
        assert!(groups[0].companions[0].path.ends_with("DSCF0001.RAF"));
    }

    #[test]
    fn scan_grouped_raw_only_becomes_display() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("DSCF0003.RAF"), b"raw only").unwrap();

        let groups = scan_grouped(dir.path()).unwrap();
        assert_eq!(groups.len(), 1);
        assert!(groups[0].display.path.to_str().unwrap().contains("DSCF0003.RAF"));
        assert!(groups[0].companions.is_empty());
    }

    #[test]
    fn paths_for_copy_modes() {
        let group = ImageGroup {
            display: ImageFile {
                path: PathBuf::from("/photos/DSCF0001.JPG"),
                size: 100,
            },
            companions: vec![ImageFile {
                path: PathBuf::from("/photos/DSCF0001.RAF"),
                size: 200,
            }],
        };

        let all = group.paths_for_copy(CopyMode::All);
        assert_eq!(all.len(), 2);

        let raw = group.paths_for_copy(CopyMode::RawOnly);
        assert_eq!(raw, vec![PathBuf::from("/photos/DSCF0001.RAF")]);

        let display = group.paths_for_copy(CopyMode::DisplayOnly);
        assert_eq!(display, vec![PathBuf::from("/photos/DSCF0001.JPG")]);
    }

    #[test]
    fn scan_skips_macosx_dir() {
        // __MACOSX is produced by macOS zip tools and must always be ignored.
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("real.jpg"), b"real").unwrap();
        let mac = dir.path().join("__MACOSX");
        fs::create_dir(&mac).unwrap();
        // Even a normal-looking JPG inside __MACOSX must be excluded.
        fs::write(mac.join("DSCF0001.jpg"), b"artifact").unwrap();

        let images = scan_images(dir.path()).unwrap();
        assert_eq!(images.len(), 1, "__MACOSX should be excluded");
        assert_eq!(
            images[0].path.file_name().unwrap().to_str().unwrap(),
            "real.jpg"
        );
    }

    #[test]
    fn scan_skips_always_excluded_dirs() {
        // Every name in ALWAYS_EXCLUDED_DIRS must be skipped unconditionally.
        for &excluded in ALWAYS_EXCLUDED_DIRS {
            let dir = tempfile::tempdir().unwrap();
            fs::write(dir.path().join("keep.jpg"), b"real").unwrap();
            let ex = dir.path().join(excluded);
            fs::create_dir(&ex).unwrap();
            fs::write(ex.join("drop.jpg"), b"skip").unwrap();

            let images = scan_images(dir.path()).unwrap();
            assert_eq!(
                images.len(),
                1,
                "dir {:?} should be excluded; got {:?}",
                excluded,
                images.iter().map(|i| &i.path).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn scan_skips_dotfile_dirs() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("visible.jpg"), b"real").unwrap();
        let hidden = dir.path().join(".hidden_dir");
        fs::create_dir(&hidden).unwrap();
        fs::write(hidden.join("sneaky.jpg"), b"skip").unwrap();

        let images = scan_images(dir.path()).unwrap();
        assert_eq!(images.len(), 1, "dotfile dirs should be skipped");
    }

    #[test]
    fn paths_for_copy_raw_only_jpg_group_returns_empty() {
        // A JPG-only group with no raw companion must return nothing for RawOnly.
        let group = ImageGroup {
            display: ImageFile {
                path: PathBuf::from("/photos/DSCF0002.JPG"),
                size: 100,
            },
            companions: vec![],
        };
        let raw = group.paths_for_copy(CopyMode::RawOnly);
        assert!(raw.is_empty(), "RawOnly should not copy a JPG-only group");
    }
}
