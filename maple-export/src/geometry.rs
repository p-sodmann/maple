//! Framing math shared by the editor preview and the final render.
//!
//! Coordinate systems, in order:
//!
//! 1. **Oriented** — the decoded source with EXIF orientation (or HEIC
//!    `irot`) already applied by `maple_import::decode_image*`. Orientation is
//!    applied there and nowhere else.
//! 2. **Frame** — the oriented image after the quarter turns, then the flips.
//!    Flips act on the turned image, so "Flip horizontal" always mirrors what
//!    is on screen. Dimensions `fw × fh`.
//! 3. **Crop** — a rectangle in frame coordinates, stored as fractions of
//!    `fw × fh`. The crop frame stays put while the fine rotation turns the
//!    image *underneath* it about the frame centre.
//!
//! Everything is recomputed from the stored settings on every change: the
//! user's crop is kept as set, and auto-crop derives an *effective* crop from
//! it for the current angle. Rotating to 10° and back therefore returns the
//! original crop — there is no ratchet and no cumulative crop loss.
//!
//! The final render composes turns, flips, rotation and crop into a single
//! inverse affine map from output pixels to oriented source pixels
//! ([`inverse_map`]); pixel centres sit at `k + 0.5`.

use crate::settings::{Aspect, CropRect, Geometry, Size};

/// Interpolation footprint, in source pixels, that must stay inside the
/// source at a rotated crop's corners (bicubic reaches two pixels out).
pub const ROTATED_MARGIN: f64 = 2.0;

/// `x' = a·x + b·y + c`, `y' = d·x + e·y + f`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Affine {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub e: f64,
    pub f: f64,
}

impl Affine {
    pub const IDENTITY: Affine = Affine { a: 1.0, b: 0.0, c: 0.0, d: 0.0, e: 1.0, f: 0.0 };

    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        (self.a * x + self.b * y + self.c, self.d * x + self.e * y + self.f)
    }

    /// `self ∘ inner`: apply `inner` first.
    pub fn then_after(&self, inner: &Affine) -> Affine {
        Affine {
            a: self.a * inner.a + self.b * inner.d,
            b: self.a * inner.b + self.b * inner.e,
            c: self.a * inner.c + self.b * inner.f + self.c,
            d: self.d * inner.a + self.e * inner.d,
            e: self.d * inner.b + self.e * inner.e,
            f: self.d * inner.c + self.e * inner.f + self.f,
        }
    }

    pub fn translate(x: f64, y: f64) -> Affine {
        Affine { c: x, f: y, ..Self::IDENTITY }
    }

    pub fn scale(sx: f64, sy: f64) -> Affine {
        Affine { a: sx, e: sy, ..Self::IDENTITY }
    }

    /// Rotation by `deg` clockwise on screen (y grows downwards).
    pub fn rotate_cw(deg: f64) -> Affine {
        let (s, c) = deg.to_radians().sin_cos();
        Affine { a: c, b: -s, c: 0.0, d: s, e: c, f: 0.0 }
    }
}

/// Frame dimensions after `quarter_turns` clockwise turns.
pub fn frame_dims(ow: f64, oh: f64, quarter_turns: u8) -> (f64, f64) {
    if quarter_turns % 2 == 1 { (oh, ow) } else { (ow, oh) }
}

/// Frame coordinates → oriented coordinates (undo flips, then turns).
pub fn frame_to_oriented(ow: f64, oh: f64, g: &Geometry) -> Affine {
    let turns = g.quarter_turns % 4;
    let (fw, fh) = frame_dims(ow, oh, turns);
    // Undo flips in the frame.
    let unflip = Affine {
        a: if g.flip_h { -1.0 } else { 1.0 },
        c: if g.flip_h { fw } else { 0.0 },
        e: if g.flip_v { -1.0 } else { 1.0 },
        f: if g.flip_v { fh } else { 0.0 },
        ..Affine::IDENTITY
    };
    // Undo the clockwise turns: (X, Y) in the turned image → (x, y).
    let unturn = match turns {
        0 => Affine::IDENTITY,
        // forward 90° cw: (x,y) → (oh − y, x); inverse: x = Y, y = oh − X
        1 => Affine { a: 0.0, b: 1.0, c: 0.0, d: -1.0, e: 0.0, f: oh },
        // forward 180°: (x,y) → (ow − x, oh − y)
        2 => Affine { a: -1.0, b: 0.0, c: ow, d: 0.0, e: -1.0, f: oh },
        // forward 270° cw: (x,y) → (y, ow − x); inverse: x = ow − Y, y = X
        _ => Affine { a: 0.0, b: -1.0, c: ow, d: 1.0, e: 0.0, f: 0.0 },
    };
    unturn.then_after(&unflip)
}

/// Crop point (frame coordinates, image rotated underneath) → frame
/// coordinates of the unrotated image.
fn unrotate(fw: f64, fh: f64, angle_deg: f64) -> Affine {
    let (cx, cy) = (fw / 2.0, fh / 2.0);
    Affine::translate(cx, cy)
        .then_after(&Affine::rotate_cw(-angle_deg))
        .then_after(&Affine::translate(-cx, -cy))
}

/// Crop rectangle in frame pixels, rounded to whole pixels — the one
/// rounding both the output size and the mapping use.
pub fn crop_px(crop: &CropRect, fw: f64, fh: f64) -> (f64, f64, f64, f64) {
    let l = (crop.left * fw).round().clamp(0.0, fw - 1.0);
    let t = (crop.top * fh).round().clamp(0.0, fh - 1.0);
    let r = (crop.right * fw).round().clamp(l + 1.0, fw);
    let b = (crop.bottom * fh).round().clamp(t + 1.0, fh);
    (l, t, r, b)
}

/// Whether every corner of `crop` (frame fractions) lands inside the source
/// with `margin` source pixels to spare, at the given angle.
pub fn corners_inside(crop: &CropRect, fw: f64, fh: f64, angle_deg: f64, margin: f64) -> bool {
    let m = unrotate(fw, fh, angle_deg);
    let eps = 1e-6;
    [(crop.left, crop.top), (crop.right, crop.top), (crop.left, crop.bottom), (crop.right, crop.bottom)]
        .iter()
        .all(|&(fx, fy)| {
            let (x, y) = m.apply(fx * fw, fy * fh);
            x >= margin - eps && y >= margin - eps && x <= fw - margin + eps && y <= fh - margin + eps
        })
}

/// The largest `s ∈ [0, 1]` such that `crop` scaled by `s` about `(cx, cy)`
/// (frame px) fits the rotated source with `margin`. 0 if even the centre
/// lies outside.
#[allow(clippy::too_many_arguments)]
fn max_scale(cx: f64, cy: f64, hw: f64, hh: f64, fw: f64, fh: f64, angle_deg: f64, margin: f64) -> f64 {
    let r = Affine::rotate_cw(-angle_deg);
    let (ox, oy) = (fw / 2.0, fh / 2.0);
    let (ux, uy) = r.apply(cx - ox, cy - oy);
    let (ax, ay) = (fw / 2.0 - margin, fh / 2.0 - margin);
    if ux.abs() > ax || uy.abs() > ay {
        return 0.0;
    }
    let mut s: f64 = 1.0;
    for (dx, dy) in [(-hw, -hh), (hw, -hh), (-hw, hh), (hw, hh)] {
        let (vx, vy) = r.apply(dx, dy);
        for (u, v, a) in [(ux, vx, ax), (uy, vy, ay)] {
            if v > 1e-12 {
                s = s.min((a - u) / v);
            } else if v < -1e-12 {
                s = s.min((-a - u) / v);
            }
        }
    }
    s.max(0.0)
}

/// The crop actually used at the current angle.
///
/// Without auto-crop this is the user's crop, unchanged (and possibly
/// exposing corners — see [`Geometry`] validity). With auto-crop the crop is
/// scaled about its own centre just enough to hide every exposed corner,
/// keeping its aspect ratio; only when that would shrink it below half of
/// what a centred crop could keep is the centre pulled towards the middle.
pub fn effective_crop(g: &Geometry, ow: f64, oh: f64) -> CropRect {
    let (fw, fh) = frame_dims(ow, oh, g.quarter_turns);
    let c = g.crop;
    if !g.auto_crop || g.angle_deg == 0.0 {
        return c;
    }
    let margin = ROTATED_MARGIN;
    let hw = c.width() * fw / 2.0;
    let hh = c.height() * fh / 2.0;
    let cx = (c.left + c.right) / 2.0 * fw;
    let cy = (c.top + c.bottom) / 2.0 * fh;

    let at = |t: f64| {
        let x = fw / 2.0 + t * (cx - fw / 2.0);
        let y = fh / 2.0 + t * (cy - fh / 2.0);
        (x, y, max_scale(x, y, hw, hh, fw, fh, g.angle_deg, margin))
    };
    let (_, _, s_centre) = at(0.0);
    let (mut x, mut y, mut s) = at(1.0);
    if s < 0.5 * s_centre {
        // Pull the centre in: largest t whose scale reaches half the best.
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..40 {
            let mid = (lo + hi) / 2.0;
            if at(mid).2 >= 0.5 * s_centre { lo = mid } else { hi = mid }
        }
        (x, y, s) = at(lo);
    }
    let s = s.min(1.0);
    CropRect {
        left: (x - hw * s) / fw,
        top: (y - hh * s) / fh,
        right: (x + hw * s) / fw,
        bottom: (y + hh * s) / fh,
    }
}

/// Whether these settings can be rendered without exposing empty corners.
pub fn is_valid(g: &Geometry, ow: f64, oh: f64) -> bool {
    let (fw, fh) = frame_dims(ow, oh, g.quarter_turns);
    let c = effective_crop(g, ow, oh);
    let margin = if g.angle_deg == 0.0 { 0.0 } else { ROTATED_MARGIN };
    c.width() > 0.0 && c.height() > 0.0 && corners_inside(&c, fw, fh, g.angle_deg, margin)
}

/// Cropped size in source pixels (before scale and cap).
pub fn crop_size(g: &Geometry, ow: f64, oh: f64) -> (u32, u32) {
    let (fw, fh) = frame_dims(ow, oh, g.quarter_turns);
    let (l, t, r, b) = crop_px(&effective_crop(g, ow, oh), fw, fh);
    ((r - l) as u32, (b - t) as u32)
}

/// Final output size: crop × scale, then the longest-edge cap (aspect kept).
pub fn output_size(g: &Geometry, size: &Size, ow: f64, oh: f64) -> (u32, u32) {
    let (cw, ch) = crop_size(g, ow, oh);
    let mut w = (cw as f64 * size.scale as f64).round().max(1.0);
    let mut h = (ch as f64 * size.scale as f64).round().max(1.0);
    if let Some(cap) = size.max_edge {
        let long = w.max(h);
        if long > cap as f64 {
            let k = cap as f64 / long;
            w = (w * k).round().max(1.0);
            h = (h * k).round().max(1.0);
        }
    }
    (w as u32, h as u32)
}

/// Output pixel coordinates (an `out_w × out_h` image of the effective crop)
/// → oriented source coordinates. Sample the source at `apply(i + 0.5,
/// j + 0.5)` (continuous, pixel centres at `k + 0.5`).
pub fn inverse_map(g: &Geometry, ow: f64, oh: f64, out_w: u32, out_h: u32) -> Affine {
    let (fw, fh) = frame_dims(ow, oh, g.quarter_turns);
    let (l, t, r, b) = crop_px(&effective_crop(g, ow, oh), fw, fh);
    let to_crop = Affine::translate(l, t).then_after(&Affine::scale((r - l) / out_w as f64, (b - t) / out_h as f64));
    frame_to_oriented(ow, oh, g)
        .then_after(&unrotate(fw, fh, g.angle_deg))
        .then_after(&to_crop)
}

/// Whether [`inverse_map`] is an exact pixel copy (aligned crop, quarter
/// turns and flips only, no resampling): every output pixel centre lands on
/// a source pixel centre.
pub fn is_exact(g: &Geometry, ow: f64, oh: f64, out_w: u32, out_h: u32) -> bool {
    g.angle_deg == 0.0 && crop_size(g, ow, oh) == (out_w, out_h)
}

/// Clamp a crop to the frame and to a minimum size, and impose `aspect`
/// (keeping the centre and the larger dimension that fits).
pub fn constrain(crop: CropRect, aspect: Aspect, ow: f64, oh: f64, quarter_turns: u8) -> CropRect {
    let (fw, fh) = frame_dims(ow, oh, quarter_turns);
    let min = 0.01;
    let mut c = CropRect {
        left: crop.left.clamp(0.0, 1.0 - min),
        top: crop.top.clamp(0.0, 1.0 - min),
        right: crop.right.clamp(min, 1.0),
        bottom: crop.bottom.clamp(min, 1.0),
    };
    if c.right - c.left < min {
        c.right = (c.left + min).min(1.0);
    }
    if c.bottom - c.top < min {
        c.bottom = (c.top + min).min(1.0);
    }
    let Some(ratio) = aspect.ratio(fw, fh) else { return c };
    let (cx, cy) = ((c.left + c.right) / 2.0 * fw, (c.top + c.bottom) / 2.0 * fh);
    let (mut w, h0) = (c.width() * fw, c.height() * fh);
    if w / h0 > ratio {
        w = h0 * ratio;
    }
    // Keep inside the frame, shifting the centre if needed.
    w = w.min(fw).min(fh * ratio);
    let h = w / ratio;
    let cx = cx.clamp(w / 2.0, fw - w / 2.0);
    let cy = cy.clamp(h / 2.0, fh - h / 2.0);
    CropRect { left: (cx - w / 2.0) / fw, top: (cy - h / 2.0) / fh, right: (cx + w / 2.0) / fw, bottom: (cy + h / 2.0) / fh }
}

/// Crop handles, as the review window numbers them: 0 moves the whole crop,
/// 1–8 run clockwise from the top-left corner (2 top edge, 4 right, 6
/// bottom, 8 left).
#[allow(clippy::too_many_arguments)]
pub fn drag_crop(start: CropRect, handle: i32, dx: f64, dy: f64, aspect: Aspect, ow: f64, oh: f64, quarter_turns: u8) -> CropRect {
    let (fw, fh) = frame_dims(ow, oh, quarter_turns);
    let min = 0.02;
    if handle == 0 {
        let dx = dx.clamp(-start.left, 1.0 - start.right);
        let dy = dy.clamp(-start.top, 1.0 - start.bottom);
        return CropRect { left: start.left + dx, right: start.right + dx, top: start.top + dy, bottom: start.bottom + dy };
    }
    let (moves_l, moves_t, moves_r, moves_b) = match handle {
        1 => (true, true, false, false),
        2 => (false, true, false, false),
        3 => (false, true, true, false),
        4 => (false, false, true, false),
        5 => (false, false, true, true),
        6 => (false, false, false, true),
        7 => (true, false, false, true),
        _ => (true, false, false, false),
    };
    let mut c = start;
    if moves_l { c.left = (start.left + dx).clamp(0.0, start.right - min); }
    if moves_r { c.right = (start.right + dx).clamp(start.left + min, 1.0); }
    if moves_t { c.top = (start.top + dy).clamp(0.0, start.bottom - min); }
    if moves_b { c.bottom = (start.bottom + dy).clamp(start.top + min, 1.0); }

    let Some(ratio) = aspect.ratio(fw, fh) else { return c };
    // Anchored: the opposite corner (or edge centre) stays where it was.
    let (mut w, mut h) = (c.width() * fw, c.height() * fh);
    let corner = moves_l != moves_r && moves_t != moves_b;
    if corner {
        // Follow whichever dimension the pointer moved further.
        if w / ratio > h { h = w / ratio } else { w = h * ratio }
    } else if moves_l || moves_r {
        h = w / ratio;
    } else {
        w = h * ratio;
    }
    // Anchor point in frame px.
    let ax = if moves_l { start.right * fw } else if moves_r { start.left * fw } else { (start.left + start.right) / 2.0 * fw };
    let ay = if moves_t { start.bottom * fh } else if moves_b { start.top * fh } else { (start.top + start.bottom) / 2.0 * fh };
    // Room available from the anchor in the growing direction(s).
    let room_w = if moves_l { ax } else if moves_r { fw - ax } else { 2.0 * ax.min(fw - ax) };
    let room_h = if moves_t { ay } else if moves_b { fh - ay } else { 2.0 * ay.min(fh - ay) };
    let k = (room_w / w).min(room_h / h).min(1.0);
    w *= k;
    h *= k;
    let (l, r) = if moves_l { (ax - w, ax) } else if moves_r { (ax, ax + w) } else { (ax - w / 2.0, ax + w / 2.0) };
    let (t, b) = if moves_t { (ay - h, ay) } else if moves_b { (ay, ay + h) } else { (ay - h / 2.0, ay + h / 2.0) };
    CropRect { left: l / fw, top: t / fh, right: r / fw, bottom: b / fh }
}

/// Angle that levels a line drawn from `(x0, y0)` to `(x1, y1)` (screen
/// coordinates of the *displayed* frame, image already rotated by
/// `current_deg`). Snaps to whichever axis the line is nearer; `None` when
/// the correction would exceed ±15°.
pub fn straighten_by_line(x0: f64, y0: f64, x1: f64, y1: f64, current_deg: f64) -> Option<f64> {
    let (dx, dy) = (x1 - x0, y1 - y0);
    if dx.hypot(dy) < 1e-6 {
        return None;
    }
    let ang = dy.atan2(dx).to_degrees(); // screen angle, clockwise positive
    // Deviation from the nearer axis, in (−45, 45].
    let mut dev = ang.rem_euclid(90.0);
    if dev > 45.0 {
        dev -= 90.0;
    }
    // Rotating the image by −dev levels the line.
    let new = current_deg - dev;
    (new.abs() <= Geometry::MAX_ANGLE + 1e-9).then_some((new * 100.0).round() / 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn g() -> Geometry {
        Geometry { auto_crop: true, ..Default::default() }
    }

    fn close(a: (f64, f64), b: (f64, f64)) -> bool {
        (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9
    }

    #[test]
    fn identity_maps_pixel_centres_to_themselves() {
        let m = inverse_map(&g(), 40.0, 30.0, 40, 30);
        assert!(close(m.apply(0.5, 0.5), (0.5, 0.5)));
        assert!(close(m.apply(39.5, 29.5), (39.5, 29.5)));
        assert!(is_exact(&g(), 40.0, 30.0, 40, 30));
    }

    #[test]
    fn a_quarter_turn_maps_corners_like_a_rotation() {
        // 4×2 oriented image, turned 90° cw → 2×4 frame. The frame's
        // top-left pixel shows the source's bottom-left.
        let mut geo = g();
        geo.quarter_turns = 1;
        let m = inverse_map(&geo, 4.0, 2.0, 2, 4);
        assert!(close(m.apply(0.5, 0.5), (0.5, 1.5)));
        // Frame top-right shows source top-left.
        assert!(close(m.apply(1.5, 0.5), (0.5, 0.5)));
        // Frame bottom-left shows source bottom-right.
        assert!(close(m.apply(0.5, 3.5), (3.5, 1.5)));
        assert_eq!(output_size(&geo, &Size::default(), 4.0, 2.0), (2, 4));
    }

    #[test]
    fn four_turns_and_two_flips_are_identity() {
        for turns in 0..4u8 {
            let mut geo = g();
            geo.quarter_turns = turns;
            let fwd = frame_to_oriented(6.0, 3.0, &geo);
            // Compare with the composition of single turns.
            let mut acc = Affine::IDENTITY;
            let (mut w, mut h) = (6.0, 3.0);
            for _ in 0..turns {
                let one = Geometry { quarter_turns: 1, ..g() };
                acc = acc.then_after(&frame_to_oriented(w, h, &one));
                (w, h) = (h, w);
            }
            for (x, y) in [(0.0, 0.0), (1.0, 2.0), (2.5, 0.5)] {
                assert!(close(fwd.apply(x, y), acc.apply(x, y)), "turns {turns}");
            }
        }
        let mut geo = g();
        geo.flip_h = true;
        geo.flip_v = true;
        let m = frame_to_oriented(6.0, 3.0, &geo);
        assert!(close(m.apply(0.0, 0.0), (6.0, 3.0)));
    }

    #[test]
    fn flips_act_on_the_turned_frame() {
        let mut geo = g();
        geo.quarter_turns = 1;
        geo.flip_h = true;
        // Frame 2×4; flipped horizontally the frame's top-left pixel is what
        // the unflipped frame shows top-right: the source's top-left.
        let m = inverse_map(&geo, 4.0, 2.0, 2, 4);
        assert!(close(m.apply(0.5, 0.5), (0.5, 0.5)));
    }

    #[test]
    fn auto_crop_hides_corners_and_is_not_cumulative() {
        for angle in [5.0, -5.0, 15.0, -15.0, 0.3] {
            let mut geo = g();
            geo.angle_deg = angle;
            let c = effective_crop(&geo, 4000.0, 3000.0);
            assert!(corners_inside(&c, 4000.0, 3000.0, angle, ROTATED_MARGIN), "{angle}: {c:?}");
            // Aspect kept, centre kept.
            assert!((c.width() / c.height() - 1.0).abs() < 1e-9);
            assert!(((c.left + c.right) / 2.0 - 0.5).abs() < 1e-9);
            // Tight: a 0.5 % larger crop would expose a corner.
            let grow = CropRect {
                left: 0.5 - c.width() * 0.5025,
                right: 0.5 + c.width() * 0.5025,
                top: 0.5 - c.height() * 0.5025,
                bottom: 0.5 + c.height() * 0.5025,
            };
            assert!(!corners_inside(&grow, 4000.0, 3000.0, angle, ROTATED_MARGIN));
            assert!(is_valid(&geo, 4000.0, 3000.0));
        }
        // Back to zero: the original crop, untouched.
        let mut geo = g();
        geo.angle_deg = 5.0;
        geo.angle_deg = 0.0;
        assert_eq!(effective_crop(&geo, 4000.0, 3000.0), CropRect::default());
    }

    #[test]
    fn without_auto_crop_a_rotated_full_frame_is_invalid_until_shrunk() {
        let mut geo = g();
        geo.auto_crop = false;
        geo.angle_deg = 5.0;
        assert!(!is_valid(&geo, 4000.0, 3000.0));
        geo.crop = CropRect { left: 0.1, top: 0.1, right: 0.9, bottom: 0.9 };
        assert!(is_valid(&geo, 4000.0, 3000.0));
    }

    #[test]
    fn an_off_centre_crop_keeps_its_centre_when_it_can() {
        let mut geo = g();
        geo.crop = CropRect { left: 0.05, top: 0.1, right: 0.45, bottom: 0.5 };
        geo.angle_deg = 5.0;
        let c = effective_crop(&geo, 4000.0, 3000.0);
        assert!(((c.left + c.right) / 2.0 - 0.25).abs() < 1e-9);
        assert!(((c.top + c.bottom) / 2.0 - 0.3).abs() < 1e-9);
        assert!(corners_inside(&c, 4000.0, 3000.0, 5.0, ROTATED_MARGIN));
    }

    #[test]
    fn rotated_map_turns_about_the_frame_centre() {
        let mut geo = g();
        geo.auto_crop = false;
        geo.angle_deg = 90.0; // beyond the UI range, but exact to check
        let m = inverse_map(&geo, 10.0, 10.0, 10, 10);
        // Image turned 90° cw on screen: the top-left of the screen shows
        // what was bottom-left in the image.
        let (x, y) = m.apply(0.5, 0.5);
        assert!((x - 0.5).abs() < 1e-9 && (y - 9.5).abs() < 1e-9, "{x},{y}");
    }

    #[test]
    fn output_size_applies_scale_then_cap() {
        let mut geo = g();
        geo.crop = CropRect { left: 0.0, top: 0.0, right: 0.5, bottom: 1.0 };
        let size = Size { scale: 2.0, max_edge: None };
        assert_eq!(output_size(&geo, &size, 4000.0, 3000.0), (4000, 6000));
        let size = Size { scale: 2.0, max_edge: Some(3000) };
        assert_eq!(output_size(&geo, &size, 4000.0, 3000.0), (2000, 3000));
    }

    #[test]
    fn constrain_imposes_aspect_and_bounds() {
        let c = constrain(CropRect::default(), Aspect::Ratio { w: 1.0, h: 1.0 }, 4000.0, 3000.0, 0);
        assert!((c.width() * 4000.0 - c.height() * 3000.0).abs() < 1e-6);
        assert!((c.height() - 1.0).abs() < 1e-9);
        // 4:5 is portrait on a landscape photo too: the ratio is literal.
        let c = constrain(CropRect::default(), Aspect::Ratio { w: 4.0, h: 5.0 }, 4000.0, 3000.0, 0);
        assert!(((c.width() * 4000.0) / (c.height() * 3000.0) - 0.8).abs() < 1e-9);
        assert!((c.height() - 1.0).abs() < 1e-9, "as tall as the frame allows");
        // Orienting it to the landscape crop gives 5:4.
        let a = Aspect::Ratio { w: 4.0, h: 5.0 }.oriented_to(4000.0, 3000.0);
        assert_eq!(a, Aspect::Ratio { w: 5.0, h: 4.0 });
        assert_eq!(a.swapped(), Aspect::Ratio { w: 4.0, h: 5.0 });
        let c = constrain(CropRect { left: -0.2, top: 0.5, right: 0.5, bottom: 0.5 }, Aspect::Free, 10.0, 10.0, 0);
        assert!(c.left >= 0.0 && c.bottom > c.top);
    }

    #[test]
    fn dragging_a_corner_with_a_fixed_aspect_keeps_the_opposite_corner() {
        let start = CropRect { left: 0.2, top: 0.2, right: 0.6, bottom: 0.6 };
        let sq = Aspect::Ratio { w: 1.0, h: 1.0 };
        let c = drag_crop(start, 5, 0.1, 0.02, sq, 1000.0, 1000.0, 0);
        assert!((c.left - 0.2).abs() < 1e-9 && (c.top - 0.2).abs() < 1e-9);
        assert!((c.width() - c.height()).abs() < 1e-9);
        assert!((c.right - 0.7).abs() < 1e-9);
        // Growing past the frame stops at the frame, aspect intact.
        let c = drag_crop(start, 5, 0.9, 0.9, sq, 1000.0, 1000.0, 0);
        assert!(c.right <= 1.0 + 1e-9 && c.bottom <= 1.0 + 1e-9);
        assert!((c.width() - c.height()).abs() < 1e-9);
    }

    #[test]
    fn moving_the_crop_stays_inside_the_frame() {
        let start = CropRect { left: 0.2, top: 0.2, right: 0.6, bottom: 0.6 };
        let c = drag_crop(start, 0, 0.9, -0.9, Aspect::Free, 10.0, 10.0, 0);
        let want = CropRect { left: 0.6, top: 0.0, right: 1.0, bottom: 0.4 };
        for (a, b) in [(c.left, want.left), (c.top, want.top), (c.right, want.right), (c.bottom, want.bottom)] {
            assert!((a - b).abs() < 1e-9, "{c:?}");
        }
        let c = drag_crop(start, 8, 0.5, 0.0, Aspect::Free, 10.0, 10.0, 0);
        assert!((c.left - 0.58).abs() < 1e-9, "min width kept: {c:?}");
    }

    #[test]
    fn straighten_by_line_snaps_to_the_nearer_axis() {
        // A horizon dropping 5° to the right → rotate −5°.
        let dy = 5f64.to_radians().tan() * 100.0;
        let a = straighten_by_line(0.0, 0.0, 100.0, dy, 0.0).unwrap();
        assert!((a + 5.0).abs() < 0.01, "{a}");
        // A doorframe leaning 3° → near-vertical, rotate to level it.
        let dx = 3f64.to_radians().tan() * 100.0;
        let a = straighten_by_line(0.0, 0.0, dx, 100.0, 0.0).unwrap();
        assert!((a - 3.0).abs() < 0.01, "{a}");
        // Corrections are relative to the current angle.
        let a = straighten_by_line(0.0, 0.0, 100.0, dy, 2.0).unwrap();
        assert!((a + 3.0).abs() < 0.01);
        assert!(straighten_by_line(0.0, 0.0, 100.0, 40.0, 0.0).is_none());
    }
}
