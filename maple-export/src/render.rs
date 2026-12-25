//! Pixels: the editor preview and the full-resolution export render, built
//! from the same geometry ([`crate::geometry`]) and the same adjustment
//! formulas ([`crate::adjust`]).
//!
//! Both start from the *oriented* decode. The preview draws the whole frame
//! (the crop is an overlay the user drags), sampled bilinearly from a
//! downscaled copy; the export draws only the effective crop from the full
//! decode — an exact pixel copy when nothing is resampled (aligned crop,
//! quarter turns, flips), Catmull-Rom bicubic for a fractional rotation —
//! then adjusts, then resizes to the output size with Lanczos3.

use image::{Rgba, Rgba32FImage, RgbImage};
#[cfg(test)]
use image::Rgb;

use std::sync::Arc;

use crate::adaint::{self, Lut3d};
use crate::adjust::Prepared;
use crate::geometry::{self, Affine};
use crate::settings::{Adjustments, CropRect, Edits, Geometry};

/// The one way a render path builds its [`Prepared`]: with the photo's
/// automatic-tone LUT when `auto` is on, computed by `lut` only then (it
/// runs a network over the photo). Building a `Prepared` any other way
/// would silently drop automatic tone from that path. An export propagates
/// the error (a missing model fails the job rather than exporting without
/// the tone the user approved); the preview may choose to draw without it.
pub fn prepare(a: &Adjustments, lut: impl FnOnce() -> Result<Arc<Lut3d>, String>) -> Result<Prepared, String> {
    let p = Prepared::new(a);
    Ok(if p.wants_lut() { p.with_lut(Some(lut()?)) } else { p })
}

pub(crate) fn threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16)
}

/// Run `f(row, row_pixels)` over the rows of an interleaved buffer in parallel.
fn par_rows<T: Send>(data: &mut [T], row_len: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    if row_len == 0 {
        return;
    }
    let rows = data.len() / row_len;
    let per = rows.div_ceil(threads()).max(1);
    std::thread::scope(|s| {
        for (k, chunk) in data.chunks_mut(per * row_len).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (i, row) in chunk.chunks_mut(row_len).enumerate() {
                    f(k * per + i, row);
                }
            });
        }
    });
}

// ── Preview ───────────────────────────────────────────────────────

/// A region of the frame (frame pixels of the full-resolution source).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

/// Render `view` of the frame — turns, flips and fine rotation applied,
/// **no crop** — into `out_w × out_h`, sampling `src`, an oriented copy of
/// the source at `src_scale` of full resolution (`ow × oh`). Areas outside
/// the source are `background`. `adjust: None` is the unadjusted original
/// ("Hold for original"), drawn with the identical framing.
#[allow(clippy::too_many_arguments)]
pub fn render_view(
    src: &RgbImage,
    ow: f64,
    oh: f64,
    g: &Geometry,
    view: View,
    out_w: u32,
    out_h: u32,
    adjust: Option<&Prepared>,
    background: [u8; 3],
) -> RgbImage {
    let frame_only = Geometry { crop: CropRect::default(), auto_crop: false, ..*g };
    let (fw, fh) = geometry::frame_dims(ow, oh, g.quarter_turns);
    // Output → frame (view), then the full inverse with a full-frame crop
    // rendered at frame resolution, then oriented → src pixels.
    let frame_map = geometry::inverse_map(&frame_only, ow, oh, fw.round() as u32, fh.round() as u32);
    let to_view = Affine::translate(view.x0, view.y0)
        .then_after(&Affine::scale((view.x1 - view.x0) / out_w as f64, (view.y1 - view.y0) / out_h as f64));
    // inverse_map expects output pixel coords of a fw×fh image; frame px
    // == those coords here, so compose directly.
    let sx = src.width() as f64 / ow;
    let sy = src.height() as f64 / oh;
    let m = Affine::scale(sx, sy).then_after(&frame_map).then_after(&to_view);

    let (w, h) = (src.width() as i64, src.height() as i64);
    let raw = src.as_raw();
    let mut out = vec![0u8; out_w as usize * out_h as usize * 3];
    par_rows(&mut out, out_w as usize * 3, |j, row| {
        for i in 0..out_w as usize {
            let (x, y) = m.apply(i as f64 + 0.5, j as f64 + 0.5);
            let px = &mut row[i * 3..i * 3 + 3];
            if x < 0.0 || y < 0.0 || x > w as f64 || y > h as f64 {
                px.copy_from_slice(&background);
                continue;
            }
            // Bilinear, clamped at the edge.
            let (fx, fy) = (x - 0.5, y - 0.5);
            let (x0, y0) = (fx.floor(), fy.floor());
            let (tx, ty) = ((fx - x0) as f32, (fy - y0) as f32);
            let at = |xx: i64, yy: i64, c: usize| -> f32 {
                let xx = xx.clamp(0, w - 1) as usize;
                let yy = yy.clamp(0, h - 1) as usize;
                raw[(yy * w as usize + xx) * 3 + c] as f32
            };
            let (x0, y0) = (x0 as i64, y0 as i64);
            let mut v = [0f32; 3];
            for (c, vc) in v.iter_mut().enumerate() {
                let top = at(x0, y0, c) * (1.0 - tx) + at(x0 + 1, y0, c) * tx;
                let bot = at(x0, y0 + 1, c) * (1.0 - tx) + at(x0 + 1, y0 + 1, c) * tx;
                *vc = (top * (1.0 - ty) + bot * ty) / 255.0;
            }
            let v = match adjust {
                Some(p) => p.apply(v),
                None => v,
            };
            for (d, s) in px.iter_mut().zip(v) {
                *d = (s * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    });
    RgbImage::from_raw(out_w, out_h, out).expect("sized above")
}

// ── Export ────────────────────────────────────────────────────────

#[inline]
fn catmull_rom(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t3 + t2 - 0.5 * t,
        1.5 * t3 - 2.5 * t2 + 1.0,
        -1.5 * t3 + 2.0 * t2 + 0.5 * t,
        0.5 * t3 - 0.5 * t2,
    ]
}

/// Draw the effective crop of `src` (oriented, full resolution, RGBA) at
/// crop resolution. Exact copy when no resampling is needed, bicubic
/// otherwise. Alpha is resampled like any other channel.
pub fn warp_crop(src: &Rgba32FImage, g: &Geometry) -> Rgba32FImage {
    let (ow, oh) = (src.width() as f64, src.height() as f64);
    let (cw, ch) = geometry::crop_size(g, ow, oh);
    let m = geometry::inverse_map(g, ow, oh, cw, ch);
    let exact = geometry::is_exact(g, ow, oh, cw, ch);
    let (w, h) = (src.width() as i64, src.height() as i64);
    let raw = src.as_raw();
    let mut out = vec![0f32; cw as usize * ch as usize * 4];
    par_rows(&mut out, cw as usize * 4, |j, row| {
        for i in 0..cw as usize {
            let (x, y) = m.apply(i as f64 + 0.5, j as f64 + 0.5);
            let px = &mut row[i * 4..i * 4 + 4];
            if exact {
                let xi = ((x - 0.5).round() as i64).clamp(0, w - 1) as usize;
                let yi = ((y - 0.5).round() as i64).clamp(0, h - 1) as usize;
                let s = (yi * w as usize + xi) * 4;
                px.copy_from_slice(&raw[s..s + 4]);
                continue;
            }
            let (fx, fy) = (x - 0.5, y - 0.5);
            let (x0, y0) = (fx.floor(), fy.floor());
            let wx = catmull_rom((fx - x0) as f32);
            let wy = catmull_rom((fy - y0) as f32);
            let (x0, y0) = (x0 as i64, y0 as i64);
            let mut acc = [0f32; 4];
            for (dy, wyv) in wy.iter().enumerate() {
                let yy = (y0 - 1 + dy as i64).clamp(0, h - 1) as usize;
                for (dx, wxv) in wx.iter().enumerate() {
                    let xx = (x0 - 1 + dx as i64).clamp(0, w - 1) as usize;
                    let k = wxv * wyv;
                    let s = (yy * w as usize + xx) * 4;
                    for c in 0..4 {
                        acc[c] += raw[s + c] * k;
                    }
                }
            }
            for (d, v) in px.iter_mut().zip(acc) {
                *d = v.clamp(0.0, 1.0);
            }
        }
    });
    Rgba32FImage::from_raw(cw, ch, out).expect("sized above")
}

/// The full export render of everything Maple itself does: geometry,
/// adjustments, output size. `src` is the oriented full-resolution decode —
/// also what automatic tone reads, the whole photo, as the preview does.
pub fn render_export(src: &Rgba32FImage, edits: &Edits) -> Result<Rgba32FImage, String> {
    let (ow, oh) = (src.width() as f64, src.height() as f64);
    let mut img = warp_crop(src, &edits.geometry);
    let prep = prepare(&edits.adjustments, || Ok(adaint::installed()?.lut_for_rgba32f(src)))?;
    if !prep.is_neutral() {
        prep.apply_rgbaf(&mut img, threads());
    }
    let (tw, th) = geometry::output_size(&edits.geometry, &edits.size, ow, oh);
    if (tw, th) != img.dimensions() {
        img = image::imageops::resize(&img, tw, th, image::imageops::FilterType::Lanczos3);
        for p in img.pixels_mut() {
            *p = Rgba(p.0.map(|v| v.clamp(0.0, 1.0)));
        }
    }
    Ok(img)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::Size;

    /// Asymmetric test card: every pixel distinct, corners labelled.
    fn card(w: u32, h: u32) -> Rgba32FImage {
        Rgba32FImage::from_fn(w, h, |x, y| Rgba([x as f32 / w as f32, y as f32 / h as f32, ((x * 7 + y * 13) % 17) as f32 / 16.0, 1.0]))
    }

    #[test]
    fn identity_export_is_bit_exact() {
        let src = card(37, 23);
        let out = render_export(&src, &Edits::default()).unwrap();
        assert_eq!(out, src);
    }

    #[test]
    fn quarter_turn_then_back_is_exact() {
        let src = card(9, 5);
        let mut e = Edits::default();
        e.geometry.quarter_turns = 1;
        let turned = render_export(&src, &e).unwrap();
        assert_eq!(turned.dimensions(), (5, 9));
        // Top-right of the turned image is the source's top-left.
        assert_eq!(turned.get_pixel(4, 0), src.get_pixel(0, 0));
        // Bottom-left is the source's bottom-right.
        assert_eq!(turned.get_pixel(0, 8), src.get_pixel(8, 4));
        e.geometry.quarter_turns = 3;
        let back = render_export(&turned, &e).unwrap();
        assert_eq!(back, src);
    }

    #[test]
    fn an_aligned_crop_is_an_exact_copy() {
        let src = card(40, 30);
        let mut e = Edits::default();
        e.geometry.crop = CropRect { left: 0.25, top: 0.1, right: 0.75, bottom: 0.5 };
        let out = render_export(&src, &e).unwrap();
        assert_eq!(out.dimensions(), (20, 12));
        assert_eq!(out.get_pixel(0, 0), src.get_pixel(10, 3));
        assert_eq!(out.get_pixel(19, 11), src.get_pixel(29, 14));
    }

    #[test]
    fn a_rotated_export_has_no_empty_corners() {
        // Constant image: any sample outside would clamp, but corners that
        // map outside would show as the bicubic edge — check validity and
        // that no pixel deviates.
        let src = Rgba32FImage::from_pixel(200, 150, Rgba([0.5, 0.5, 0.5, 1.0]));
        for angle in [5.0, -5.0, 15.0] {
            let mut e = Edits::default();
            e.geometry.angle_deg = angle;
            assert!(geometry::is_valid(&e.geometry, 200.0, 150.0));
            let out = render_export(&src, &e).unwrap();
            assert!(out.pixels().all(|p| (p.0[0] - 0.5).abs() < 1e-5));
            assert!(out.width() < 200 && out.height() < 150);
        }
    }

    #[test]
    fn rotation_matches_the_preview_mapping() {
        // A bright dot must land in the same relative place in the export
        // and in a preview rendered at a quarter of the resolution.
        let (w, h) = (400u32, 300u32);
        let mut src = Rgba32FImage::from_pixel(w, h, Rgba([0.0, 0.0, 0.0, 1.0]));
        for y in 95..105 {
            for x in 295..305 {
                src.put_pixel(x, y, Rgba([1.0, 1.0, 1.0, 1.0]));
            }
        }
        let mut e = Edits::default();
        e.geometry.angle_deg = 5.0;
        e.geometry.crop = CropRect { left: 0.1, top: 0.1, right: 0.9, bottom: 0.9 };
        e.geometry.auto_crop = false;
        let out = render_export(&src, &e).unwrap();
        let centroid = |img: &dyn Fn(u32, u32) -> f32, ww: u32, hh: u32| {
            let (mut sx, mut sy, mut s) = (0.0, 0.0, 0.0);
            for y in 0..hh {
                for x in 0..ww {
                    let v = img(x, y);
                    sx += v * (x as f32 + 0.5);
                    sy += v * (y as f32 + 0.5);
                    s += v;
                }
            }
            (sx / s / ww as f32, sy / s / hh as f32)
        };
        let (ex, ey) = centroid(&|x, y| out.get_pixel(x, y).0[0], out.width(), out.height());

        // Preview: whole frame at 1/4 scale, then read the crop region.
        let small = image::imageops::resize(&src, 100, 75, image::imageops::FilterType::Triangle);
        let small8 = RgbImage::from_fn(100, 75, |x, y| { let p = small.get_pixel(x, y).0; Rgb([p[0], p[1], p[2]].map(|v| (v * 255.0) as u8)) });
        let view = View { x0: 40.0, y0: 30.0, x1: 360.0, y1: 270.0 };
        let pv = render_view(&small8, 400.0, 300.0, &e.geometry, view, 320, 240, None, [0, 0, 0]);
        let (px, py) = centroid(&|x, y| pv.get_pixel(x, y).0[0] as f32, 320, 240);
        assert!((ex - px).abs() < 0.01 && (ey - py).abs() < 0.01, "export {ex},{ey} preview {px},{py}");
    }

    #[test]
    fn scale_and_cap_size_the_output() {
        let src = card(40, 30);
        let mut e = Edits::default();
        e.size = Size { scale: 2.0, max_edge: Some(50) };
        assert_eq!(render_export(&src, &e).unwrap().dimensions(), (50, 38));
    }

    #[test]
    fn hold_for_original_keeps_the_framing() {
        let src8 = RgbImage::from_fn(64, 48, |x, y| Rgb([(x * 4) as u8, (y * 5) as u8, 90]));
        let mut g = Geometry::default();
        g.angle_deg = 3.0;
        let view = View { x0: 0.0, y0: 0.0, x1: 64.0, y1: 48.0 };
        let adj = Prepared::new(&crate::settings::Adjustments { brightness: 60.0, ..Default::default() });
        let edited = render_view(&src8, 64.0, 48.0, &g, view, 64, 48, Some(&adj), [0, 0, 0]);
        let original = render_view(&src8, 64.0, 48.0, &g, view, 64, 48, None, [0, 0, 0]);
        // Same exposed (background) pixels in both: identical framing.
        for (a, b) in edited.pixels().zip(original.pixels()) {
            assert_eq!(a.0 == [0, 0, 0], b.0 == [0, 0, 0]);
        }
    }

    /// Step 6's check, over the whole matrix: ±5°, 0° and a quarter turn
    /// followed by +5°; landscape and portrait sources (an EXIF-rotated
    /// photo reaches here as an already-oriented portrait array); free and
    /// fixed aspect; full and off-centre crops. For every case the export
    /// samples only inside the source, keeps the requested aspect, and
    /// shows what the preview showed for the same crop.
    #[test]
    fn exports_match_the_preview_across_rotations_aspects_and_crops() {
        use crate::settings::Aspect;
        // Smooth but asymmetric in every direction, so bilinear and bicubic
        // agree closely and any misplacement shows as a difference.
        let card = |w: u32, h: u32| {
            Rgba32FImage::from_fn(w, h, |x, y| {
                let (u, v) = (x as f32 / w as f32, y as f32 / h as f32);
                Rgba([u, v, 0.5 + 0.4 * (6.0 * u + 3.0 * v).sin() * u, 1.0])
            })
        };
        let cases = [(5.0, 0u8), (-5.0, 0), (0.0, 0), (5.0, 1)];
        let aspects = [Aspect::Free, Aspect::Ratio { w: 4.0, h: 5.0 }];
        let crops = [CropRect::default(), CropRect { left: 0.05, top: 0.2, right: 0.6, bottom: 0.9 }];
        for (sw, sh) in [(480u32, 360u32), (360, 480)] {
            let src = card(sw, sh);
            let (ow, oh) = (sw as f64, sh as f64);
            let small = image::imageops::resize(&src, sw / 2, sh / 2, image::imageops::FilterType::Triangle);
            let small8 = RgbImage::from_fn(sw / 2, sh / 2, |x, y| {
                let p = small.get_pixel(x, y).0;
                Rgb([p[0], p[1], p[2]].map(|v| (v * 255.0).round() as u8))
            });
            for &(angle, turns) in &cases {
                for &aspect in &aspects {
                    for &crop in &crops {
                        let mut e = Edits::default();
                        e.geometry.quarter_turns = turns;
                        e.geometry.angle_deg = angle;
                        e.geometry.aspect = aspect;
                        e.geometry.crop = geometry::constrain(crop, aspect, ow, oh, turns);
                        // With manual adjustments too, through the same formulas.
                        e.adjustments.brightness = 15.0;
                        e.adjustments.contrast = 12.0;
                        e.adjustments.temperature = -20.0;
                        let tag = format!("{sw}x{sh} {angle}° turns {turns} {aspect:?} {crop:?}");
                        assert!(geometry::is_valid(&e.geometry, ow, oh), "{tag}");

                        let out = render_export(&src, &e).unwrap();
                        let (cw, ch) = out.dimensions();
                        // Every output pixel's centre maps inside the source.
                        let m = geometry::inverse_map(&e.geometry, ow, oh, cw, ch);
                        for (i, j) in [(0, 0), (cw - 1, 0), (0, ch - 1), (cw - 1, ch - 1)] {
                            let (x, y) = m.apply(i as f64 + 0.5, j as f64 + 0.5);
                            assert!(x >= 0.0 && y >= 0.0 && x <= ow && y <= oh, "{tag}: corner at {x},{y}");
                        }
                        if let Aspect::Ratio { w, h } = aspect {
                            let want = w / h;
                            let got = cw as f64 / ch as f64;
                            assert!((got - want).abs() * ch as f64 <= 1.5, "{tag}: aspect {got} vs {want}");
                        }

                        // Preview of the same crop, read from the half-size copy.
                        let c = geometry::effective_crop(&e.geometry, ow, oh);
                        let (fw, fh) = geometry::frame_dims(ow, oh, turns);
                        let view = View { x0: c.left * fw, y0: c.top * fh, x1: c.right * fw, y1: c.bottom * fh };
                        let (pw, ph) = ((cw / 2).max(1), (ch / 2).max(1));
                        let prep = Prepared::new(&e.adjustments);
                        let pv = render_view(&small8, ow, oh, &e.geometry, view, pw, ph, Some(&prep), [255, 0, 255]);
                        let ex = image::imageops::resize(&out, pw, ph, image::imageops::FilterType::Triangle);
                        let mut diff = 0.0f64;
                        for (a, b) in ex.pixels().zip(pv.pixels()) {
                            for k in 0..3 {
                                diff += (a.0[k] as f64 * 255.0 - b.0[k] as f64).abs();
                            }
                        }
                        let mean = diff / (pw * ph * 3) as f64;
                        assert!(mean < 3.0, "{tag}: preview and export differ by {mean:.2}/255 on average");
                        // Nothing exposed in the preview either.
                        assert!(!pv.pixels().any(|p| p.0 == [255, 0, 255]), "{tag}: exposed corner in preview");
                    }
                }
            }
        }
    }

    /// Automatic tone in the preview is automatic tone in the export: the
    /// preview predicts its LUT from the 8-bit copy of the whole decode, the
    /// export from the `f32` decode itself, and on a rotated off-centre crop
    /// the two renders still agree. The LUT reads the whole photo, never the
    /// crop, so framing cannot change it.
    #[test]
    #[ignore = "needs the Auto model: python3 scripts/adaint/fetch_model.py"]
    fn auto_tone_in_the_preview_is_auto_tone_in_the_export() {
        adaint::configure(
            std::env::var_os("MAPLE_ADAINT_MODEL")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| maple_state::config_dir().join("models").join(adaint::MODEL_FILE)),
        );
        let (sw, sh) = (320u32, 240u32);
        let src = Rgba32FImage::from_fn(sw, sh, |x, y| {
            let (u, v) = (x as f32 / sw as f32, y as f32 / sh as f32);
            Rgba([0.25 + 0.3 * u, 0.2 + 0.25 * v, 0.3 + 0.2 * (5.0 * u).sin().abs(), 1.0])
        });
        let (ow, oh) = (sw as f64, sh as f64);
        let full8 = RgbImage::from_fn(sw, sh, |x, y| Rgb(src.get_pixel(x, y).0[..3].try_into().map(|p: [f32; 3]| p.map(|v| (v * 255.0).round() as u8)).unwrap()));
        let mut e = Edits::default();
        e.geometry.angle_deg = 4.0;
        e.geometry.crop = CropRect { left: 0.1, top: 0.15, right: 0.7, bottom: 0.85 };
        e.adjustments.auto = 100.0;
        e.adjustments.contrast = 10.0;

        let plain = render_export(&src, &Edits { adjustments: Adjustments { auto: 0.0, ..e.adjustments }, ..e }).unwrap();
        let out = render_export(&src, &e).unwrap();
        let (cw, ch) = out.dimensions();
        let moved: f64 = out.pixels().zip(plain.pixels()).map(|(a, b)| (a.0[0] - b.0[0]).abs() as f64).sum::<f64>() / (cw * ch) as f64;
        assert!(moved > 0.01, "auto tone changed nothing ({moved})");

        let prep = prepare(&e.adjustments, || Ok(adaint::installed()?.lut_for_rgb8(&full8))).unwrap();
        let c = geometry::effective_crop(&e.geometry, ow, oh);
        let view = View { x0: c.left * ow, y0: c.top * oh, x1: c.right * ow, y1: c.bottom * oh };
        let pv = render_view(&full8, ow, oh, &e.geometry, view, cw, ch, Some(&prep), [255, 0, 255]);
        let mut diff = 0.0f64;
        for (a, b) in out.pixels().zip(pv.pixels()) {
            for k in 0..3 {
                diff += (a.0[k] as f64 * 255.0 - b.0[k] as f64).abs();
            }
        }
        let mean = diff / (cw * ch * 3) as f64;
        assert!(mean < 3.0, "preview and export differ by {mean:.2}/255 on average");
    }

    /// Straightening never eats into the crop: the effective crop is derived
    /// from the stored one each time, so +5°, then −5°, then 0° returns the
    /// exact crop the user drew, and reset returns an exact copy.
    #[test]
    fn straightening_back_and_forth_loses_no_crop() {
        let src = card(300, 200);
        let mut g = Geometry::default();
        g.crop = CropRect { left: 0.1, top: 0.15, right: 0.8, bottom: 0.9 };
        let drawn = g.crop;
        for a in [5.0, -5.0, 12.0, 0.0] {
            g.angle_deg = a;
            let _ = geometry::effective_crop(&g, 300.0, 200.0);
        }
        assert_eq!(geometry::effective_crop(&g, 300.0, 200.0), drawn);
        let reset = render_export(&src, &Edits::default()).unwrap();
        assert_eq!(reset.as_raw(), src.as_raw());
    }
}
