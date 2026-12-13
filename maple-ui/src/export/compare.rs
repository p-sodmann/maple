//! Compare an exported file with its original: the review window's answer to
//! "what did the export actually do to this photo".
//!
//! The question only makes sense if toggling between the two shows the
//! same pixels in the same place, so the original is never shown as itself.
//! It is drawn through the job's **own** geometry (the edits frozen into the
//! job, not the draft, which may have changed since) with no adjustments and
//! no enhancement, and mapped onto the export's pixel grid: export pixel
//! `(x, y)` is the point of the effective crop at the same fraction. What is
//! left between the two is exactly what colour, restoration and
//! super-resolution did.
//!
//! One zoom and one centre, in export pixels, drive both. Each view change
//! renders *both* images at the view's physical size on one worker thread,
//! so the toggle itself is a property flip in Slint and costs nothing.
//! Nothing full-size is made for the original: it is sampled from the
//! source decode the same way the editing preview is ([`render_view`]),
//! which keeps memory at one source decode plus one export decode.

use std::path::PathBuf;
use std::sync::mpsc;

use image::RgbImage;
use maple_export::geometry;
use maple_export::render::{render_view, View};
use maple_export::{Geometry, SourceRef};

use super::preview::Loader;

/// Long edge of the downscaled copies used when the view is zoomed out far
/// enough not to need the full decode.
const SMALL_EDGE: u32 = 2048;
/// Highest magnification, physical px per export px.
pub(crate) const MAX_SCALE: f64 = 8.0;
const BACKGROUND: [u8; 3] = [24, 22, 20];

/// What to compare.
pub(crate) struct Open {
    pub token: u64,
    pub source: SourceRef,
    pub geometry: Geometry,
    pub export: PathBuf,
}

/// A region of the export (export px) to draw at `out_w × out_h`.
pub(crate) struct ViewReq {
    pub token: u64,
    pub seq: u64,
    pub view: View,
    pub out_w: u32,
    pub out_h: u32,
}

enum Msg {
    Open(Box<Open>),
    View(ViewReq),
    Close,
}

pub(crate) enum CompareReply {
    Opened { token: u64, w: u32, h: u32 },
    Failed { token: u64, error: String },
    Rendered { token: u64, seq: u64, export: RgbImage, original: RgbImage },
}

pub(crate) struct CompareService {
    tx: mpsc::Sender<Msg>,
}

impl CompareService {
    pub fn start(loader: Loader, deliver: impl Fn(CompareReply) + Send + 'static) -> Self {
        let (tx, rx) = mpsc::channel::<Msg>();
        std::thread::Builder::new()
            .name("export-compare".into())
            .spawn(move || worker(rx, loader, deliver))
            .expect("spawn compare worker");
        CompareService { tx }
    }

    pub fn open(&self, o: Open) {
        let _ = self.tx.send(Msg::Open(Box::new(o)));
    }

    pub fn view(&self, v: ViewReq) {
        let _ = self.tx.send(Msg::View(v));
    }

    /// Drop both decodes.
    pub fn close(&self) {
        let _ = self.tx.send(Msg::Close);
    }
}

struct Pair {
    full: RgbImage,
    small: RgbImage,
}

impl Pair {
    fn new(full: RgbImage) -> Self {
        let long = full.width().max(full.height());
        let small = if long > SMALL_EDGE {
            let k = SMALL_EDGE as f64 / long as f64;
            image::imageops::resize(
                &full,
                ((full.width() as f64 * k).round() as u32).max(1),
                ((full.height() as f64 * k).round() as u32).max(1),
                image::imageops::FilterType::Triangle,
            )
        } else {
            full.clone()
        };
        Pair { full, small }
    }

    /// The copy with enough resolution for `px_per_full_px` display pixels
    /// per full-resolution pixel.
    fn for_scale(&self, px_per_full_px: f64) -> &RgbImage {
        let k = self.small.width() as f64 / self.full.width().max(1) as f64;
        if px_per_full_px <= k { &self.small } else { &self.full }
    }
}

struct Loaded {
    token: u64,
    export: Pair,
    source: Pair,
    geometry: Geometry,
}

fn load(o: &Open, loader: &Loader) -> Result<Loaded, String> {
    if !o.export.exists() {
        return Err(format!("The exported file is gone: {}", o.export.display()));
    }
    let export = maple_import::decode_image(&o.export)
        .map_err(|e| format!("Could not read the export: {e:#}"))?
        .to_rgb8();
    let source = loader(&o.source).map_err(|e| format!("Could not read the original: {e}"))?.to_rgb8();
    Ok(Loaded { token: o.token, export: Pair::new(export), source: Pair::new(source), geometry: o.geometry })
}

/// The source-frame region (frame px) that `view` of a `w × h` export shows.
pub(crate) fn original_view(g: &Geometry, ow: f64, oh: f64, w: u32, h: u32, view: View) -> View {
    let (fw, fh) = geometry::frame_dims(ow, oh, g.quarter_turns);
    let (l, t, r, b) = geometry::crop_px(&geometry::effective_crop(g, ow, oh), fw, fh);
    let kx = (r - l) / w.max(1) as f64;
    let ky = (b - t) / h.max(1) as f64;
    View { x0: l + view.x0 * kx, y0: t + view.y0 * ky, x1: l + view.x1 * kx, y1: t + view.y1 * ky }
}

fn render(l: &Loaded, v: &ViewReq) -> (RgbImage, RgbImage) {
    let (w, h) = (l.export.full.width(), l.export.full.height());
    let (out_w, out_h) = (v.out_w.max(1), v.out_h.max(1));
    let per_export_px = out_w as f64 / (v.view.x1 - v.view.x0).max(1e-9);

    let plain = Geometry { auto_crop: false, ..Geometry::default() };
    let export = render_view(
        l.export.for_scale(per_export_px),
        w as f64,
        h as f64,
        &plain,
        v.view,
        out_w,
        out_h,
        None,
        BACKGROUND,
    );

    let (ow, oh) = (l.source.full.width() as f64, l.source.full.height() as f64);
    let fv = original_view(&l.geometry, ow, oh, w, h, v.view);
    let per_source_px = out_w as f64 / (fv.x1 - fv.x0).max(1e-9);
    let original = render_view(
        l.source.for_scale(per_source_px),
        ow,
        oh,
        &l.geometry,
        fv,
        out_w,
        out_h,
        None,
        BACKGROUND,
    );
    (export, original)
}

fn worker(rx: mpsc::Receiver<Msg>, loader: Loader, deliver: impl Fn(CompareReply)) {
    let mut loaded: Option<Loaded> = None;
    while let Ok(first) = rx.recv() {
        let mut batch = vec![first];
        while let Ok(m) = rx.try_recv() {
            batch.push(m);
        }
        // Coalesce: an open superseded by a later open/close is never
        // decoded, a view superseded by a later view is never drawn.
        for k in 0..batch.len() {
            let later = &batch[k + 1..];
            let skip = match &batch[k] {
                Msg::Open(_) => later.iter().any(|m| matches!(m, Msg::Open(_) | Msg::Close)),
                Msg::View(_) => later.iter().any(|m| matches!(m, Msg::View(_) | Msg::Open(_) | Msg::Close)),
                Msg::Close => false,
            };
            if skip {
                continue;
            }
            match &batch[k] {
                Msg::Close => loaded = None,
                Msg::Open(o) => {
                    loaded = None; // free the previous pair before decoding the next
                    match load(o, &loader) {
                        Ok(l) => {
                            let (w, h) = (l.export.full.width(), l.export.full.height());
                            loaded = Some(l);
                            deliver(CompareReply::Opened { token: o.token, w, h });
                        }
                        Err(error) => deliver(CompareReply::Failed { token: o.token, error }),
                    }
                }
                Msg::View(v) => {
                    let Some(l) = loaded.as_ref().filter(|l| l.token == v.token) else { continue };
                    let (export, original) = render(l, v);
                    deliver(CompareReply::Rendered { token: v.token, seq: v.seq, export, original });
                }
            }
        }
    }
}

// ── Zoom geometry ─────────────────────────────────────────────────

/// Magnification and centre, in physical px per export px and export px.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Zoom {
    pub scale: f64,
    pub cx: f64,
    pub cy: f64,
}

/// The scale at which a `w × h` image just fits a `vw × vh` view.
pub(crate) fn fit_scale(w: u32, h: u32, vw: f64, vh: f64) -> f64 {
    (vw / w.max(1) as f64).min(vh / h.max(1) as f64).max(1e-6)
}

/// The whole image, centred.
pub(crate) fn fit(w: u32, h: u32, vw: f64, vh: f64) -> Zoom {
    Zoom { scale: fit_scale(w, h, vw, vh), cx: w as f64 / 2.0, cy: h as f64 / 2.0 }
}

/// Keep the scale between fit (or 100 %, whichever is smaller) and
/// [`MAX_SCALE`], and the centre where the view stays on the image: an axis
/// that fits entirely is centred, one that does not stops at its edges, so
/// dragging past an edge does not bank up travel that has to be undone.
pub(crate) fn clamp(z: Zoom, w: u32, h: u32, vw: f64, vh: f64) -> Zoom {
    let min = fit_scale(w, h, vw, vh).min(1.0);
    let scale = z.scale.clamp(min, MAX_SCALE.max(min));
    let axis = |c: f64, span: u32, v: f64| {
        let span = span as f64;
        let half = v / scale / 2.0;
        if half * 2.0 >= span { span / 2.0 } else { c.clamp(half, span - half) }
    };
    Zoom { scale, cx: axis(z.cx, w, vw), cy: axis(z.cy, h, vh) }
}

/// Change the scale keeping the image point under `(px, py)` (view px from
/// the top-left) where it is: what is being checked is rarely in the middle.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zoom_about(z: Zoom, scale: f64, px: f64, py: f64, w: u32, h: u32, vw: f64, vh: f64) -> Zoom {
    let ix = z.cx + (px - vw / 2.0) / z.scale;
    let iy = z.cy + (py - vh / 2.0) / z.scale;
    let s = clamp(Zoom { scale, ..z }, w, h, vw, vh).scale;
    clamp(Zoom { scale: s, cx: ix - (px - vw / 2.0) / s, cy: iy - (py - vh / 2.0) / s }, w, h, vw, vh)
}

/// The export region a view shows and the pixel size to draw it at. Only
/// the part on the image is drawn; Slint centres it, which is exactly where
/// the clamp put it.
pub(crate) fn region(z: Zoom, w: u32, h: u32, vw: f64, vh: f64) -> (View, u32, u32) {
    let (hw, hh) = (vw / z.scale / 2.0, vh / z.scale / 2.0);
    let x0 = (z.cx - hw).max(0.0);
    let x1 = (z.cx + hw).min(w as f64);
    let y0 = (z.cy - hh).max(0.0);
    let y1 = (z.cy + hh).min(h as f64);
    let out_w = ((x1 - x0) * z.scale).round().clamp(1.0, vw.max(1.0)) as u32;
    let out_h = ((y1 - y0) * z.scale).round().clamp(1.0, vh.max(1.0)) as u32;
    (View { x0, y0, x1, y1 }, out_w, out_h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use maple_export::CropRect;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn the_original_view_maps_the_export_onto_the_crop() {
        // 4000×3000 source, crop the middle half, exported 2× (4000×3000).
        let g = Geometry {
            crop: CropRect { left: 0.25, top: 0.25, right: 0.75, bottom: 0.75 },
            auto_crop: false,
            ..Geometry::default()
        };
        let whole = View { x0: 0.0, y0: 0.0, x1: 4000.0, y1: 3000.0 };
        let v = original_view(&g, 4000.0, 3000.0, 4000, 3000, whole);
        assert!(close(v.x0, 1000.0) && close(v.y0, 750.0) && close(v.x1, 3000.0) && close(v.y1, 2250.0), "{v:?}");
        // One export pixel is half a source pixel.
        let px = original_view(&g, 4000.0, 3000.0, 4000, 3000, View { x0: 10.0, y0: 20.0, x1: 11.0, y1: 21.0 });
        assert!(close(px.x0, 1005.0) && close(px.x1, 1005.5) && close(px.y0, 760.0), "{px:?}");
    }

    #[test]
    fn the_original_view_follows_a_quarter_turn() {
        // Portrait after one turn: frame is 3000×4000.
        let g = Geometry { quarter_turns: 1, auto_crop: false, ..Geometry::default() };
        let v = original_view(&g, 4000.0, 3000.0, 1500, 2000, View { x0: 0.0, y0: 0.0, x1: 1500.0, y1: 2000.0 });
        assert!(close(v.x1, 3000.0) && close(v.y1, 4000.0), "{v:?}");
    }

    /// The point of the whole view: toggling must not move anything. Export
    /// a photo through the real pipeline (turned, straightened, cropped,
    /// upscaled 2×) and check the original drawn here lands on the same
    /// pixels — and that being off by even a few pixels would show.
    #[test]
    fn the_original_lines_up_with_a_real_export() {
        let (sw, sh) = (300u32, 200u32);
        let val = |x: f64, y: f64| (128.0 + 100.0 * (x / 6.0).sin() * (y / 8.0).cos()) as u8;
        let src = RgbImage::from_fn(sw, sh, |x, y| {
            let v = val(x as f64, y as f64);
            image::Rgb([v, v, 255 - v])
        });
        let edits = maple_export::Edits {
            geometry: Geometry {
                quarter_turns: 1,
                angle_deg: 4.0,
                auto_crop: true,
                crop: CropRect { left: 0.2, top: 0.15, right: 0.85, bottom: 0.8 },
                ..Geometry::default()
            },
            size: maple_export::Size { scale: 2.0, ..maple_export::Size::default() },
            ..maple_export::Edits::default()
        };
        let srcf = image::DynamicImage::ImageRgb8(src.clone()).to_rgba32f();
        let exported = image::DynamicImage::ImageRgba32F(maple_export::render::render_export(&srcf, &edits).unwrap()).to_rgb8();
        let (w, h) = exported.dimensions();
        let l = Loaded { token: 1, export: Pair::new(exported.clone()), source: Pair::new(src), geometry: edits.geometry };

        let mean_diff = |dx: i64| {
            let v = ViewReq { token: 1, seq: 1, view: View { x0: 0.0, y0: 0.0, x1: w as f64, y1: h as f64 }, out_w: w, out_h: h };
            let (_, original) = render(&l, &v);
            let (mut sum, mut n) = (0u64, 0u64);
            // Stay clear of the border, where the two resamplers differ.
            for y in 8..h as i64 - 8 {
                for x in 8 + dx.abs()..w as i64 - 8 - dx.abs() {
                    let a = exported.get_pixel(x as u32, y as u32)[0] as i64;
                    let b = original.get_pixel((x + dx) as u32, y as u32)[0] as i64;
                    sum += (a - b).unsigned_abs();
                    n += 1;
                }
            }
            sum as f64 / n as f64
        };
        let aligned = mean_diff(0);
        let shifted = mean_diff(4);
        assert!(aligned < 3.0, "aligned mean difference {aligned}");
        assert!(shifted > aligned * 4.0, "a 4 px shift should be obvious: {aligned} vs {shifted}");
    }

    #[test]
    fn fit_shows_everything_and_draws_at_the_fitted_size() {
        let z = fit(4000, 2000, 1000.0, 1000.0);
        assert!(close(z.scale, 0.25));
        let (v, w, h) = region(z, 4000, 2000, 1000.0, 1000.0);
        assert_eq!(v, View { x0: 0.0, y0: 0.0, x1: 4000.0, y1: 2000.0 });
        assert_eq!((w, h), (1000, 500));
    }

    #[test]
    fn one_to_one_draws_the_view_from_export_pixels() {
        let z = clamp(Zoom { scale: 1.0, cx: 2000.0, cy: 1000.0 }, 4000, 2000, 800.0, 600.0);
        let (v, w, h) = region(z, 4000, 2000, 800.0, 600.0);
        assert!(close(v.x1 - v.x0, 800.0) && close(v.y1 - v.y0, 600.0));
        assert_eq!((w, h), (800, 600));
    }

    #[test]
    fn the_centre_stops_at_the_edge() {
        let z = clamp(Zoom { scale: 1.0, cx: -500.0, cy: 99999.0 }, 4000, 2000, 800.0, 600.0);
        assert!(close(z.cx, 400.0) && close(z.cy, 1700.0), "{z:?}");
    }

    #[test]
    fn zooming_keeps_the_point_under_the_pointer() {
        let (w, h, vw, vh) = (4000, 3000, 800.0, 600.0);
        let z = clamp(Zoom { scale: 0.5, cx: 2000.0, cy: 1500.0 }, w, h, vw, vh);
        let (px, py) = (600.0, 200.0);
        let before = (z.cx + (px - vw / 2.0) / z.scale, z.cy + (py - vh / 2.0) / z.scale);
        let n = zoom_about(z, 2.0, px, py, w, h, vw, vh);
        let after = (n.cx + (px - vw / 2.0) / n.scale, n.cy + (py - vh / 2.0) / n.scale);
        assert!(close(before.0, after.0) && close(before.1, after.1), "{before:?} {after:?}");
    }

    #[test]
    fn the_scale_is_bounded() {
        let z = clamp(Zoom { scale: 100.0, cx: 0.0, cy: 0.0 }, 4000, 3000, 800.0, 600.0);
        assert!(close(z.scale, MAX_SCALE));
        let z = clamp(Zoom { scale: 0.0001, cx: 0.0, cy: 0.0 }, 4000, 3000, 800.0, 600.0);
        assert!(close(z.scale, 0.2));
        // A small export may be shown at 100 % even though fit is larger.
        let z = clamp(Zoom { scale: 1.0, cx: 0.0, cy: 0.0 }, 200, 100, 800.0, 600.0);
        assert!(close(z.scale, 1.0));
    }
}
