//! Per-photo edit settings and per-session output settings.
//!
//! Everything here is plain data: references and numbers, never pixels.
//! A draft holds one [`Edits`] value and a job holds its own *copy*, so a
//! job is immutable by construction — nothing in a later draft can reach it.
//!
//! Defaults are the values the UI starts from and the values a missing JSON
//! field reads as, so records written by an older build load unchanged.
//! Explicit zeroes are ordinary values (`guard: Some(0.0)` disables the
//! frequency blend; it is not "unset"), which is why the backend-default
//! guard is an `Option` rather than a sentinel number.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

// ── Geometry ──────────────────────────────────────────────────────

/// Crop edges as fractions of the oriented, rotated frame (see
/// [`crate::geometry`]). `0,0,1,1` is the whole frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CropRect {
    pub left: f64,
    pub top: f64,
    pub right: f64,
    pub bottom: f64,
}

impl Default for CropRect {
    fn default() -> Self {
        Self { left: 0.0, top: 0.0, right: 1.0, bottom: 1.0 }
    }
}

impl CropRect {
    pub fn width(&self) -> f64 {
        self.right - self.left
    }
    pub fn height(&self) -> f64 {
        self.bottom - self.top
    }
    pub fn is_full(&self) -> bool {
        *self == Self::default()
    }
}

/// Crop aspect constraint. `Original` follows the oriented source frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Aspect {
    #[default]
    Free,
    Original,
    /// Width over height, taken literally: `Ratio { w: 4.0, h: 5.0 }` is a
    /// portrait crop on any photo. Choosing a ratio in the editor orients it
    /// to the crop already drawn ([`Aspect::oriented_to`]) and **Swap**
    /// flips it, so both orientations are reachable and the stored value
    /// always says what will be exported.
    Ratio { w: f64, h: f64 },
}

impl Aspect {
    /// Width over height of the crop in frame pixels, `None` for free.
    pub fn ratio(self, fw: f64, fh: f64) -> Option<f64> {
        match self {
            Aspect::Free => None,
            Aspect::Original => Some(fw / fh),
            Aspect::Ratio { w, h } => Some(w / h),
        }
    }

    /// The same ratio, portrait for landscape and vice versa.
    pub fn swapped(self) -> Aspect {
        match self {
            Aspect::Ratio { w, h } => Aspect::Ratio { w: h, h: w },
            a => a,
        }
    }

    /// The ratio turned to match a crop's shape (`crop_w`/`crop_h` in frame
    /// pixels): what choosing "4:5" on a landscape crop should mean first.
    pub fn oriented_to(self, crop_w: f64, crop_h: f64) -> Aspect {
        match self {
            Aspect::Ratio { w, h } if (w >= h) != (crop_w >= crop_h) => self.swapped(),
            a => a,
        }
    }
}

/// Framing: orientation fixes, straightening and crop. EXIF orientation is
/// *not* stored here — it belongs to the source and is applied exactly once
/// before any of these.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Geometry {
    /// Clockwise quarter turns, 0..=3.
    pub quarter_turns: u8,
    pub flip_h: bool,
    pub flip_v: bool,
    /// Fine straightening angle in degrees, clockwise positive, −15..=15.
    pub angle_deg: f64,
    pub crop: CropRect,
    pub aspect: Aspect,
    /// Grow the crop's scale just enough that a rotated frame shows no
    /// empty corners.
    pub auto_crop: bool,
}

impl Default for Geometry {
    fn default() -> Self {
        Self {
            quarter_turns: 0,
            flip_h: false,
            flip_v: false,
            angle_deg: 0.0,
            crop: CropRect::default(),
            aspect: Aspect::Free,
            auto_crop: true,
        }
    }
}

impl Geometry {
    pub const MAX_ANGLE: f64 = 15.0;

    pub fn is_identity(&self) -> bool {
        self.quarter_turns.is_multiple_of(4)
            && !self.flip_h
            && !self.flip_v
            && self.angle_deg == 0.0
            && self.crop.is_full()
    }
}

// ── Adjustments ───────────────────────────────────────────────────

/// Colour adjustments. The manual sliders are each −100..=100 with 0
/// neutral; `auto` is 0..=100, how much of the photo's AdaInt LUT to mix in
/// (0 off). Applied identically by the preview and the full render (see
/// [`crate::adjust`]). Independent of `enhance.py`'s `--contrast`, which
/// mixes CLAHE.
///
/// `auto` stores an *amount*, never the LUT: the table is a deterministic
/// function of the photo ([`crate::adaint`]), so a job recomputes exactly
/// what the preview showed, and "Apply to remaining" copying the amount
/// gives every photo its own table rather than pasting one photo's onto
/// another.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Adjustments {
    pub temperature: f32,
    pub brightness: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub shadows: f32,
    pub highlights: f32,
    pub auto: f32,
}

impl Adjustments {
    pub fn is_neutral(&self) -> bool {
        *self == Self::default()
    }
}

// ── Enhancement ───────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SrBackend {
    #[default]
    Off,
    RealEsrgan,
    SeedVr2,
    Kandinsky,
}

impl SrBackend {
    pub const ALL: [SrBackend; 4] = [Self::Off, Self::RealEsrgan, Self::SeedVr2, Self::Kandinsky];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::RealEsrgan => "Real-ESRGAN",
            Self::SeedVr2 => "SeedVR2",
            Self::Kandinsky => "Kandinsky ImageSR 2.0",
        }
    }

    /// The `enhance.py --backend` value; `None` for Off.
    pub fn cli_name(self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::RealEsrgan => Some("realesrgan"),
            Self::SeedVr2 => Some("seedvr2"),
            Self::Kandinsky => Some("kandinsky"),
        }
    }

    pub fn is_generative(self) -> bool {
        matches!(self, Self::SeedVr2 | Self::Kandinsky)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum JpegRepair {
    /// FBCNN on JPEG sources only (enhance.py's default).
    #[default]
    Auto,
    Off,
    Always,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct KandinskySettings {
    /// 0..=8.
    pub creativity: u8,
    /// Frequency-guard sigma in output px; 0 disables the blend.
    pub guard: f32,
}

impl Default for KandinskySettings {
    fn default() -> Self {
        Self { creativity: 3, guard: 6.0 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SeedVr2Settings {
    /// `None` = the backend's scale-dependent default, `max(1.5, 1.5 × scale)`.
    pub guard: Option<f32>,
}

impl SeedVr2Settings {
    pub fn effective_guard(&self, scale: f32) -> f32 {
        self.guard.unwrap_or_else(|| (1.5 * scale).max(1.5))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FaceModel {
    #[default]
    Gfpgan,
    Codeformer,
}

/// Restoration and super-resolution. Nothing here runs in the editor
/// preview; it is executed by the enhancement worker after submission.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Enhancement {
    /// SCUNet blend 0..=1; 0 skips denoising.
    pub denoise: f32,
    pub jpeg_repair: JpegRepair,
    pub backend: SrBackend,
    /// 0..=1 blend of the SR result over the plain resize.
    pub sr_strength: f32,
    /// Per-model settings are kept side by side so switching models never
    /// carries one model's numbers into another.
    pub kandinsky: KandinskySettings,
    pub seedvr2: SeedVr2Settings,
    pub adaptive: bool,
    pub faces: bool,
    pub face_model: FaceModel,
}

impl Default for Enhancement {
    fn default() -> Self {
        Self {
            denoise: 0.0,
            jpeg_repair: JpegRepair::Off,
            backend: SrBackend::Off,
            sr_strength: 1.0,
            kandinsky: KandinskySettings::default(),
            seedvr2: SeedVr2Settings::default(),
            adaptive: false,
            faces: false,
            face_model: FaceModel::Gfpgan,
        }
    }
}

impl Enhancement {
    /// Whether this needs the Python worker at all. A plain export — no
    /// restoration, no tone, no SR — renders in Maple alone.
    pub fn needs_worker(&self) -> bool {
        self.denoise > 0.0
            // Auto too: deciding whether a file needs repair is the worker's job.
            || self.jpeg_repair != JpegRepair::Off
            || (self.backend != SrBackend::Off && self.sr_strength > 0.0)
            || self.faces
    }

    /// Guard sigma the job will use, `None` where the backend has no guard.
    pub fn effective_guard(&self, scale: f32) -> Option<f32> {
        match self.backend {
            SrBackend::Kandinsky => Some(self.kandinsky.guard),
            SrBackend::SeedVr2 => Some(self.seedvr2.effective_guard(scale)),
            _ => None,
        }
    }
}

// ── Size ──────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Size {
    /// 1, 2 or 4 relative to the cropped frame.
    pub scale: f32,
    /// Longest output edge cap in px; `None` = uncapped.
    pub max_edge: Option<u32>,
}

impl Default for Size {
    fn default() -> Self {
        Self { scale: 1.0, max_edge: None }
    }
}

// ── Per-photo bundle ──────────────────────────────────────────────

/// Everything a user can set for one photo.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Edits {
    pub geometry: Geometry,
    pub adjustments: Adjustments,
    pub enhancement: Enhancement,
    pub size: Size,
}

impl Edits {
    /// "Apply settings to remaining…": colour, enhancement and size travel,
    /// framing never does — each photo keeps its own crop and rotation.
    pub fn with_shared_from(mut self, other: &Edits) -> Edits {
        self.adjustments = other.adjustments;
        self.enhancement = other.enhancement;
        self.size = other.size;
        self
    }
}

// ── Output (per session) ─────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OutputFormat {
    #[default]
    Jpeg,
    Png,
    Webp,
    /// 16 bits per channel.
    Tiff16,
}

impl OutputFormat {
    pub const ALL: [OutputFormat; 4] = [Self::Jpeg, Self::Png, Self::Webp, Self::Tiff16];

    pub fn extension(self) -> &'static str {
        match self {
            Self::Jpeg => "jpg",
            Self::Png => "png",
            Self::Webp => "webp",
            Self::Tiff16 => "tif",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Jpeg => "JPEG",
            Self::Png => "PNG",
            Self::Webp => "WebP",
            Self::Tiff16 => "TIFF 16-bit",
        }
    }

    /// Whether `quality` means anything for this format.
    pub fn uses_quality(self) -> bool {
        matches!(self, Self::Jpeg | Self::Webp)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MetadataPolicy {
    /// Copy camera EXIF (make, model, exposure, capture time).
    pub keep_exif: bool,
    /// Drop GPS even when EXIF is kept.
    pub strip_gps: bool,
}

impl Default for MetadataPolicy {
    fn default() -> Self {
        Self { keep_exif: true, strip_gps: true }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OutputSettings {
    pub dir: PathBuf,
    /// Filename template without extension; see [`crate::naming`].
    pub naming: String,
    pub format: OutputFormat,
    /// 1..=100, used by JPEG and WebP.
    pub quality: u8,
    pub metadata: MetadataPolicy,
}

impl Default for OutputSettings {
    fn default() -> Self {
        Self {
            dir: PathBuf::new(),
            naming: crate::naming::DEFAULT_TEMPLATE.to_owned(),
            format: OutputFormat::Jpeg,
            quality: 92,
            metadata: MetadataPolicy::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Step 8: each model keeps its own numbers across a switch, the guard
    /// in force is always the selected model's, and explicit zeroes (guard
    /// 0 = no frequency blend, strength 0, creativity 0) survive a save.
    #[test]
    fn switching_models_keeps_each_models_settings_apart() {
        let mut e = Enhancement { backend: SrBackend::Kandinsky, ..Default::default() };
        e.kandinsky = KandinskySettings { creativity: 0, guard: 0.0 };
        e.backend = SrBackend::SeedVr2;
        e.seedvr2.guard = Some(4.5);
        assert_eq!(e.effective_guard(2.0), Some(4.5));
        e.backend = SrBackend::Kandinsky;
        assert_eq!(e.effective_guard(2.0), Some(0.0), "Kandinsky's own zero, not SeedVR2's 4.5");
        assert_eq!(e.kandinsky.creativity, 0);
        e.backend = SrBackend::RealEsrgan;
        assert_eq!(e.effective_guard(2.0), None);
        e.backend = SrBackend::SeedVr2;
        assert_eq!(e.effective_guard(4.0), Some(4.5));
        e.seedvr2.guard = None;
        assert_eq!(e.effective_guard(4.0), Some(6.0), "auto: 1.5 × scale");

        e.sr_strength = 0.0;
        e.denoise = 0.0;
        e.backend = SrBackend::Kandinsky;
        let back: Enhancement = serde_json::from_str(&serde_json::to_string(&e).unwrap()).unwrap();
        assert_eq!(back, e);
        assert_eq!(back.kandinsky.guard, 0.0);
        assert_eq!(back.sr_strength, 0.0);
    }

    #[test]
    fn only_real_work_starts_the_worker() {
        let mut e = Enhancement::default();
        assert!(!e.needs_worker());
        e.backend = SrBackend::Kandinsky;
        e.sr_strength = 0.0;
        assert!(!e.needs_worker(), "0 % strength runs no model");
        e.sr_strength = 1.0;
        assert!(e.needs_worker(), "1× Kandinsky still runs the model");
        let e = Enhancement { jpeg_repair: JpegRepair::Auto, ..Default::default() };
        assert!(e.needs_worker());
    }
}
