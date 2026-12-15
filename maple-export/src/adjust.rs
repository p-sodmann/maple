//! Manual colour adjustments — one formula for the preview and the export.
//!
//! Pixels are `f32` RGB in 0..=1, sRGB-encoded. The order is fixed and is
//! the same everywhere:
//!
//! 0. automatic tone: the photo's AdaInt LUT ([`crate::adaint`]), mixed in
//!    by `auto` percent, in sRGB — the space the network was trained in. It
//!    comes first so every manual slider corrects *its* result;
//! 1. linear light: brightness (exposure, ±1 EV), temperature (warm/cool
//!    channel gains), saturation (around Rec. 709 luma);
//! 2. sRGB: contrast (linear about mid-grey), then shadows and highlights
//!    (smooth luminance lifts peaking at ⅓ and ⅔).
//!
//! A neutral slider is skipped outright, so all-neutral settings return the
//! input bit for bit. Manual contrast is unrelated to `enhance.py`'s
//! `--contrast`, which mixes in CLAHE local contrast.
//!
//! The LUT is not part of [`Adjustments`] — it is derived from the photo, so
//! [`Prepared::new`] cannot know it. A caller whose adjustments have `auto`
//! set supplies it with [`Prepared::with_lut`]; without one, `auto` is
//! ignored, which is why every render path goes through
//! [`crate::render::prepare`] instead of building a `Prepared` itself.

use std::sync::Arc;

use crate::adaint::Lut3d;
use crate::settings::Adjustments;

#[inline]
pub fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

#[inline]
pub fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

/// Precomputed coefficients for one [`Adjustments`] value.
#[derive(Debug, Clone)]
pub struct Prepared {
    /// The photo's LUT and how much of it to mix in (0..=1).
    lut: Option<(Arc<Lut3d>, f32)>,
    /// The manual sliders are all neutral.
    manual_neutral: bool,
    auto: f32,
    linear: bool,
    exposure: f32,
    gain_r: f32,
    gain_b: f32,
    saturation: f32,
    contrast: Option<f32>,
    shadows: f32,
    highlights: f32,
    neutral: bool,
}

impl Prepared {
    pub fn new(a: &Adjustments) -> Self {
        let t = a.temperature / 100.0;
        let exposure = 2f32.powf(a.brightness / 100.0);
        Prepared {
            lut: None,
            manual_neutral: Adjustments { auto: 0.0, ..*a }.is_neutral(),
            auto: a.auto.clamp(0.0, 100.0) / 100.0,
            linear: a.brightness != 0.0 || a.temperature != 0.0 || a.saturation != 0.0,
            exposure,
            gain_r: 1.0 + 0.25 * t,
            gain_b: 1.0 - 0.25 * t,
            saturation: 1.0 + a.saturation / 100.0,
            contrast: (a.contrast != 0.0).then(|| {
                // Slider ±100 → slope ×(1/2 … 2), symmetric in log space.
                2f32.powf(a.contrast / 100.0)
            }),
            shadows: 0.14 * a.shadows / 100.0,
            highlights: 0.14 * a.highlights / 100.0,
            neutral: Adjustments { auto: 0.0, ..*a }.is_neutral(),
        }
    }

    /// Supply the photo's LUT. Only takes effect when `auto` is non-zero, so
    /// passing one for a photo with automatic tone off costs nothing.
    pub fn with_lut(mut self, lut: Option<Arc<Lut3d>>) -> Self {
        self.lut = lut.filter(|_| self.auto > 0.0).map(|l| (l, self.auto));
        self.neutral = self.manual_neutral && self.lut.is_none();
        self
    }

    /// Whether `auto` is set, i.e. whether a LUT is worth computing.
    pub fn wants_lut(&self) -> bool {
        self.auto > 0.0
    }

    pub fn is_neutral(&self) -> bool {
        self.neutral
    }

    /// Adjust one sRGB pixel.
    #[inline]
    pub fn apply(&self, px: [f32; 3]) -> [f32; 3] {
        if self.neutral {
            return px;
        }
        let [mut r, mut g, mut b] = px;
        if let Some((lut, k)) = &self.lut {
            let o = lut.apply([r, g, b]);
            r += (o[0] - r) * k;
            g += (o[1] - g) * k;
            b += (o[2] - b) * k;
        }
        if self.linear {
            let (mut lr, mut lg, mut lb) = (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b));
            lr *= self.exposure * self.gain_r;
            lg *= self.exposure;
            lb *= self.exposure * self.gain_b;
            if self.saturation != 1.0 {
                let y = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
                lr = y + (lr - y) * self.saturation;
                lg = y + (lg - y) * self.saturation;
                lb = y + (lb - y) * self.saturation;
            }
            r = linear_to_srgb(lr.clamp(0.0, 1.0));
            g = linear_to_srgb(lg.clamp(0.0, 1.0));
            b = linear_to_srgb(lb.clamp(0.0, 1.0));
        }
        if let Some(k) = self.contrast {
            r = (r - 0.5) * k + 0.5;
            g = (g - 0.5) * k + 0.5;
            b = (b - 0.5) * k + 0.5;
        }
        if self.shadows != 0.0 || self.highlights != 0.0 {
            let l = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
            let fs = 6.75 * l * (1.0 - l) * (1.0 - l);
            let fh = 6.75 * l * l * (1.0 - l);
            let d = self.shadows * fs + self.highlights * fh;
            r += d;
            g += d;
            b += d;
        }
        [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
    }

    /// Adjust interleaved 8-bit RGB in place (the editor preview), split
    /// across `threads` scoped workers.
    pub fn apply_rgb8(&self, data: &mut [u8], threads: usize) {
        if self.neutral {
            return;
        }
        let chunk = (data.len() / 3).div_ceil(threads.max(1)).max(1) * 3;
        std::thread::scope(|s| {
            for part in data.chunks_mut(chunk) {
                s.spawn(move || {
                    for px in part.chunks_exact_mut(3) {
                        let out = self.apply([px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0]);
                        for (d, v) in px.iter_mut().zip(out) {
                            *d = (v * 255.0).round() as u8;
                        }
                    }
                });
            }
        });
    }

    /// Adjust interleaved `f32` RGBA in place; alpha is untouched.
    pub fn apply_rgbaf(&self, data: &mut [f32], threads: usize) {
        if self.neutral {
            return;
        }
        let chunk = (data.len() / 4).div_ceil(threads.max(1)).max(1) * 4;
        std::thread::scope(|s| {
            for part in data.chunks_mut(chunk) {
                s.spawn(move || {
                    for px in part.chunks_exact_mut(4) {
                        let out = self.apply([px[0], px[1], px[2]]);
                        px[..3].copy_from_slice(&out);
                    }
                });
            }
        });
    }

    /// Adjust interleaved `f32` RGB in place.
    pub fn apply_rgbf(&self, data: &mut [f32], threads: usize) {
        if self.neutral {
            return;
        }
        let chunk = (data.len() / 3).div_ceil(threads.max(1)).max(1) * 3;
        std::thread::scope(|s| {
            for part in data.chunks_mut(chunk) {
                s.spawn(move || {
                    for px in part.chunks_exact_mut(3) {
                        let out = self.apply([px[0], px[1], px[2]]);
                        px.copy_from_slice(&out);
                    }
                });
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp() -> Vec<u8> {
        (0..=255u8).flat_map(|v| [v, v.wrapping_mul(7), 255 - v]).collect()
    }

    #[test]
    fn neutral_preserves_pixels_exactly() {
        let mut d = ramp();
        Prepared::new(&Adjustments::default()).apply_rgb8(&mut d, 4);
        assert_eq!(d, ramp());
        let mut f: Vec<f32> = ramp().iter().map(|&v| v as f32 / 255.0).collect();
        let orig = f.clone();
        Prepared::new(&Adjustments::default()).apply_rgbf(&mut f, 4);
        assert_eq!(f, orig);
    }

    #[test]
    fn each_slider_moves_in_its_direction() {
        let grey = [0.4f32, 0.4, 0.4];
        let p = |a: Adjustments| Prepared::new(&a).apply(grey);
        let warm = p(Adjustments { temperature: 50.0, ..Default::default() });
        assert!(warm[0] > grey[0] && warm[2] < grey[2]);
        let bright = p(Adjustments { brightness: 50.0, ..Default::default() });
        assert!(bright.iter().all(|&v| v > 0.4));
        let shadows = p(Adjustments { shadows: 100.0, ..Default::default() });
        assert!(shadows[0] > 0.4);
        let low = Prepared::new(&Adjustments { contrast: 100.0, ..Default::default() }).apply([0.3; 3]);
        assert!(low[0] < 0.3);
        let vivid = Prepared::new(&Adjustments { saturation: 100.0, ..Default::default() }).apply([0.6, 0.4, 0.4]);
        assert!(vivid[0] > 0.6 && vivid[1] < 0.4);
    }

    #[test]
    fn eight_bit_and_float_paths_agree() {
        let a = Adjustments { temperature: 30.0, brightness: -20.0, contrast: 40.0, saturation: 25.0, shadows: 30.0, highlights: -30.0, auto: 0.0 };
        let p = Prepared::new(&a);
        let mut d = ramp();
        p.apply_rgb8(&mut d, 3);
        let mut f: Vec<f32> = ramp().iter().map(|&v| v as f32 / 255.0).collect();
        p.apply_rgbf(&mut f, 2);
        for (a, b) in d.iter().zip(&f) {
            assert!((*a as f32 - b * 255.0).abs() <= 0.5 + 1e-3);
        }
    }

    #[test]
    fn shadows_and_highlights_stay_monotone() {
        for (s, h) in [(100.0, 0.0), (-100.0, 0.0), (0.0, 100.0), (0.0, -100.0)] {
            let p = Prepared::new(&Adjustments { shadows: s, highlights: h, ..Default::default() });
            let mut prev = -1.0;
            for i in 0..=100 {
                let v = p.apply([i as f32 / 100.0; 3])[0];
                assert!(v >= prev - 1e-6, "{s},{h} at {i}");
                prev = v;
            }
        }
    }

    #[test]
    fn auto_mixes_the_lut_by_its_amount_and_needs_one() {
        // A LUT that inverts every channel.
        let mut inv = Lut3d::identity();
        for v in &mut inv.table {
            *v = 1.0 - *v;
        }
        let inv = Arc::new(inv);
        let px = [0.2f32, 0.5, 0.8];
        let full = Prepared::new(&Adjustments { auto: 100.0, ..Default::default() }).with_lut(Some(inv.clone()));
        let o = full.apply(px);
        assert!((o[0] - 0.8).abs() < 1e-5 && (o[2] - 0.2).abs() < 1e-5);
        let half = Prepared::new(&Adjustments { auto: 50.0, ..Default::default() }).with_lut(Some(inv.clone()));
        assert!((half.apply(px)[0] - 0.5).abs() < 1e-5);
        // Off: the LUT is dropped and the result is bit-exact.
        let off = Prepared::new(&Adjustments::default()).with_lut(Some(inv));
        assert!(off.is_neutral());
        assert_eq!(off.apply(px), px);
        // On without a LUT: nothing to mix, still neutral.
        let none = Prepared::new(&Adjustments { auto: 100.0, ..Default::default() });
        assert!(none.wants_lut() && none.is_neutral());
    }
}
