//! Where the local enhancement tooling lives and whether it can run.
//!
//! Plain export never needs any of this. Restoration and super-resolution
//! run in `scripts/enhance` under its own virtualenv; this module answers,
//! without starting Python, "can the selected settings run here, and what
//! will the first run download?" — the setup modal's preflight.

use std::path::{Path, PathBuf};

use crate::settings::{Enhancement, JpegRepair, SrBackend};

/// Kandinsky's model directory under `models/` (sr_backends.KANDINSKY_MODEL).
const KANDINSKY_DIR: &str = "Kandinsky-ImageSR-2.0";
const SEEDVR2_DIR: &str = "ComfyUI-SeedVR2_VideoUpscaler";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnhanceEnv {
    /// `scripts/enhance`.
    pub dir: PathBuf,
    pub python: PathBuf,
}

/// A preflight finding about the enhancement environment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Readiness {
    /// Blocks submission of these settings.
    Missing(String),
    /// Will work, but the first job downloads something.
    Download(String),
}

impl EnhanceEnv {
    /// Find the tooling. `explicit` (settings/env) wins; otherwise the
    /// checkout this binary was built from, then beside the executable.
    pub fn locate(explicit: Option<PathBuf>) -> Option<EnhanceEnv> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(p) = explicit {
            candidates.push(p);
        }
        if let Some(p) = std::env::var_os("MAPLE_ENHANCE_DIR") {
            candidates.push(PathBuf::from(p));
        }
        candidates.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../scripts/enhance"));
        if let Ok(exe) = std::env::current_exe()
            && let Some(d) = exe.parent() {
                candidates.push(d.join("enhance"));
            }
        candidates.into_iter().find_map(|d| Self::at(&d))
    }

    /// The tooling at `dir`, if it has `enhance.py` and a virtualenv.
    pub fn at(dir: &Path) -> Option<EnhanceEnv> {
        if !dir.join("enhance.py").is_file() {
            return None;
        }
        let python = [".venv/bin/python", ".venv/Scripts/python.exe"]
            .iter()
            .map(|p| dir.join(p))
            .find(|p| p.is_file())?;
        Some(EnhanceEnv { dir: dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf()), python })
    }

    /// The installer a macOS app bundle carries
    /// (`Maple.app/Contents/Resources/enhance/install.sh`), if this binary
    /// runs from one.
    pub fn bundled_installer() -> Option<PathBuf> {
        let exe = std::env::current_exe().ok()?;
        let p = exe.parent()?.join("../Resources/enhance/install.sh");
        p.is_file().then(|| p.canonicalize().unwrap_or(p))
    }

    /// What to tell someone whose settings need the tools when none are
    /// installed: run the bundled installer if there is one, else set up
    /// the source checkout's copy.
    pub fn not_installed_message(installer: Option<&Path>, install_dir: &Path) -> String {
        match installer {
            Some(sh) => format!(
                "AI enhancement is not installed yet. To install it (several GB), run in Terminal:  \"{}\"  — it sets up {}. Or set Super-resolution to Off and Denoise to 0% for a plain export.",
                sh.display(),
                install_dir.display()
            ),
            None => "Enhancement needs the local tools in scripts/enhance (run `uv sync --locked --extra all --extra kandinsky` there, or scripts/enhance/install.sh). Set Super-resolution to Off and Denoise to 0% for a plain export.".into(),
        }
    }

    pub fn models(&self) -> PathBuf {
        self.dir.join("models")
    }

    /// What `enh` needs that is not here, and what it will download.
    pub fn check(&self, enh: &Enhancement) -> Vec<Readiness> {
        let mut out = Vec::new();
        let models = self.models();
        let weight = |file: &str, what: &str, out: &mut Vec<Readiness>| {
            if !models.join(file).is_file() {
                out.push(Readiness::Download(format!("{what} weights ({file}) download on first use")));
            }
        };
        if enh.denoise > 0.0 {
            weight("scunet_color_real_psnr.pth", "SCUNet denoise", &mut out);
        }
        if enh.jpeg_repair != JpegRepair::Off {
            weight("fbcnn_color.pth", "FBCNN JPEG repair", &mut out);
        }
        if enh.faces {
            match enh.face_model {
                crate::settings::FaceModel::Gfpgan => weight("GFPGANv1.4.pth", "GFPGAN", &mut out),
                crate::settings::FaceModel::Codeformer => weight("codeformer.pth", "CodeFormer", &mut out),
            }
        }
        if enh.sr_strength > 0.0 {
            // Real-ESRGAN is the baseline every generative backend guards against.
            let guarded = enh.effective_guard(2.0).is_some_and(|g| g > 0.0);
            if enh.backend == SrBackend::RealEsrgan || guarded {
                weight("RealESRGAN_x4plus.pth", "Real-ESRGAN", &mut out);
            }
            match enh.backend {
                SrBackend::Kandinsky => {
                    if !models.join(KANDINSKY_DIR).join("model_index.json").is_file() {
                        out.push(Readiness::Download(
                            "Kandinsky ImageSR 2.0 downloads about 8 GB on its first run".into(),
                        ));
                    }
                }
                SrBackend::SeedVr2
                    if !self.dir.join(SEEDVR2_DIR).is_dir() => {
                        out.push(Readiness::Missing(format!(
                            "SeedVR2 is not installed — run setup_seedvr2.sh in {}",
                            self.dir.display()
                        )));
                    }
                _ => {}
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_env(with: &[&str]) -> (tempfile::TempDir, EnhanceEnv) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("enhance.py"), "").unwrap();
        std::fs::create_dir_all(dir.path().join(".venv/bin")).unwrap();
        std::fs::write(dir.path().join(".venv/bin/python"), "").unwrap();
        std::fs::create_dir_all(dir.path().join("models")).unwrap();
        for f in with {
            let p = dir.path().join("models").join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, "").unwrap();
        }
        let env = EnhanceEnv::at(dir.path()).unwrap();
        (dir, env)
    }

    #[test]
    fn the_message_names_the_bundled_installer_when_there_is_one() {
        let m = EnhanceEnv::not_installed_message(Some(Path::new("/Applications/Maple.app/Contents/Resources/enhance/install.sh")), Path::new("/Users/x/Library/Application Support/maple/enhance"));
        assert!(m.contains("install.sh\"") && m.contains("Application Support/maple/enhance"), "{m}");
        assert!(EnhanceEnv::not_installed_message(None, Path::new("/x")).contains("scripts/enhance"));
    }

    #[test]
    fn a_folder_without_a_venv_is_not_an_environment() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("enhance.py"), "").unwrap();
        assert!(EnhanceEnv::at(dir.path()).is_none());
    }

    #[test]
    fn plain_settings_need_nothing() {
        let (_d, env) = fake_env(&[]);
        assert!(env.check(&Enhancement::default()).is_empty());
    }

    #[test]
    fn kandinsky_reports_its_download_and_the_guard_baseline() {
        let (_d, env) = fake_env(&[]);
        let mut e = Enhancement::default();
        e.backend = SrBackend::Kandinsky;
        let r = env.check(&e);
        assert_eq!(r.len(), 2, "{r:?}");
        e.kandinsky.guard = 0.0;
        assert_eq!(env.check(&e).len(), 1, "guard 0 skips the baseline");
    }

    #[test]
    fn missing_seedvr2_blocks() {
        let (_d, env) = fake_env(&["RealESRGAN_x4plus.pth"]);
        let mut e = Enhancement::default();
        e.backend = SrBackend::SeedVr2;
        assert!(matches!(env.check(&e)[..], [Readiness::Missing(_)]));
    }
}
