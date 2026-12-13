//! The interactive review window: one photo at a time, every control on one
//! screen, **Export & Next** to queue and advance.
//!
//! The session (snapshot, drafts, submissions) lives in the export
//! [`Manager`](super::Manager); this window only edits drafts and asks the
//! queue to accept jobs, so closing it leaves submitted work running.
//! Everything shown is derived from the session on each [`push`], which is
//! what keeps the filename, the preview and the controls describing the same
//! draft however fast the user navigates: the preview result for a photo the
//! user has left is discarded by sequence number and index.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::time::{Duration, Instant};

use maple_export::geometry::{self, constrain, drag_crop, straighten_by_line};
use maple_export::queue::{Resubmit, SubmitError};
use maple_export::render::View;
use maple_export::{Aspect, CropRect, Edits, JobState, Session, SrBackend};
use slint::{ComponentHandle, Image, Model, ModelRc, Rgb8Pixel, SharedPixelBuffer, SharedString, Timer, TimerMode, VecModel};

use super::compare::{self, CompareReply, CompareService, Zoom};
use super::preview::{self, PreviewService, Reply, Request};
use crate::{ExportReviewWindow, FilmItem};

const SCALES: [f32; 3] = [1.0, 2.0, 4.0];
/// Clicks on the primary button closer together than this are one click.
const DOUBLE_CLICK: Duration = Duration::from_millis(400);
/// Fit-mode padding around the frame, logical px.
const PAD: f64 = 16.0;

struct Ui {
    index: usize,
    seq: u64,
    dims: HashMap<usize, (f64, f64)>,
    full_zoom: bool,
    /// 100 % view centre, frame px.
    center: (f64, f64),
    holding: bool,
    drag_start: Option<CropRect>,
    line_angle: Option<f64>,
    area: (u32, u32),
    last_submit: Option<Instant>,
    status: (String, bool),
    custom: (f64, f64),
    loading: bool,
    error: String,
    /// The compare view, when open; `compare_token` tells its replies from
    /// those of one closed earlier.
    compare: Option<CompareUi>,
    compare_token: u64,
}

struct CompareUi {
    token: u64,
    /// The export's pixel size, once decoded.
    dims: Option<(u32, u32)>,
    zoom: Zoom,
    seq: u64,
}

struct Review {
    window: ExportReviewWindow,
    preview: PreviewService,
    compare: CompareService,
    ui: RefCell<Ui>,
    film: Rc<VecModel<FilmItem>>,
    save_timer: Timer,
}

thread_local! {
    static REVIEW: RefCell<Option<Rc<Review>>> = const { RefCell::new(None) };
}

fn review() -> Option<Rc<Review>> {
    REVIEW.with(|r| r.borrow().clone())
}

/// Open the review window on the manager's session.
pub(crate) fn open(is_dark: bool) {
    let has = super::with(|m| m.state.session.as_ref().is_some_and(|s| !s.is_empty()));
    if !has {
        return;
    }
    if review().is_none() {
        match build() {
            Ok(r) => REVIEW.with(|cell| *cell.borrow_mut() = Some(r)),
            Err(e) => {
                tracing::error!("export: could not build the review window: {e}");
                return;
            }
        }
    }
    let Some(r) = review() else { return };
    let pos = super::with(|m| m.state.session.as_ref().map_or(0, |s| s.position));
    r.window.set_dark(is_dark);
    rebuild_film(&r);
    go_to(&r, pos);
    if let Err(e) = r.window.show() {
        tracing::error!("export: could not show the review window: {e}");
    }
}

/// A new session replaces the old one: drop per-photo caches.
pub(crate) fn session_changed() {
    if let Some(r) = review() {
        {
            let mut ui = r.ui.borrow_mut();
            ui.dims.clear();
            ui.index = 0;
        }
        rebuild_film(&r);
    }
}

pub(crate) fn set_dark(dark: bool) {
    if let Some(r) = review() {
        r.window.set_dark(dark);
    }
}

/// Queue progress changed (called by the dispatcher).
pub(crate) fn queue_changed() {
    if let Some(r) = review()
        && r.window.window().is_visible() {
            refresh_film_states(&r);
            push(&r);
        }
}

fn session<R>(f: impl FnOnce(&Session) -> R) -> Option<R> {
    super::with(|m| m.state.session.as_ref().map(f))
}

fn session_mut<R>(f: impl FnOnce(&mut Session) -> R) -> Option<R> {
    super::with(|m| m.state.session.as_mut().map(f))
}

fn build() -> Result<Rc<Review>, slint::PlatformError> {
    let window = ExportReviewWindow::new()?;
    let weak = window.as_weak();
    let preview = PreviewService::start(preview::default_loader(), move |reply| {
        let weak = weak.clone();
        let _ = weak.upgrade_in_event_loop(move |_| {
            if let Some(r) = review() {
                on_reply(&r, reply);
            }
        });
    });
    let weak = window.as_weak();
    let compare = CompareService::start(preview::default_loader(), move |reply| {
        let weak = weak.clone();
        let _ = weak.upgrade_in_event_loop(move |_| {
            if let Some(r) = review() {
                on_compare_reply(&r, reply);
            }
        });
    });
    let film = Rc::new(VecModel::<FilmItem>::default());
    window.set_film(ModelRc::from(film.clone()));

    let r = Rc::new(Review {
        window,
        preview,
        compare,
        ui: RefCell::new(Ui {
            index: 0,
            seq: 0,
            dims: HashMap::new(),
            full_zoom: false,
            center: (0.0, 0.0),
            holding: false,
            drag_start: None,
            line_angle: None,
            area: (0, 0),
            last_submit: None,
            status: (String::new(), false),
            custom: (16.0, 9.0),
            loading: false,
            error: String::new(),
            compare: None,
            compare_token: 0,
        }),
        film,
        save_timer: Timer::default(),
    });
    wire(&r);
    Ok(r)
}

// ── Wiring ────────────────────────────────────────────────────────

fn wire(r: &Rc<Review>) {
    let w = &r.window;
    // Callbacks look the review up again rather than capturing it, so the
    // window never holds a strong reference to itself.
    macro_rules! cb {
        ($method:ident, |$r:ident $(, $a:ident : $t:ty)*| $body:expr) => {
            w.$method(move |$($a: $t),*| {
                if let Some($r) = review() {
                    $body;
                }
            });
        };
    }

    cb!(on_area_resized, |r, pw: i32, ph: i32| {
        r.ui.borrow_mut().area = (pw.max(0) as u32, ph.max(0) as u32);
        render(&r);
        compare_reclamp(&r, |z, _, _, _, _| z);
    });
    cb!(on_compare_requested, |r| compare_open(&r));
    cb!(on_compare_closed, |r| compare_close(&r));
    cb!(on_compare_zoom, |r, what: i32| {
        compare_reclamp(&r, |z, w, h, vw, vh| match what {
            0 => compare::fit(w, h, vw, vh),
            1 => compare::zoom_about(z, 1.0, vw / 2.0, vh / 2.0, w, h, vw, vh),
            2 => compare::zoom_about(z, z.scale * 1.5, vw / 2.0, vh / 2.0, w, h, vw, vh),
            _ => compare::zoom_about(z, z.scale / 1.5, vw / 2.0, vh / 2.0, w, h, vw, vh),
        });
    });
    cb!(on_compare_wheel, |r, delta: f32, x: f32, y: f32| {
        let sf = r.window.window().scale_factor() as f64;
        // Same feel as the import zoom: one notch ≈ 1.35×, and a trackpad's
        // large deltas clamped so one flick is not a jump to the limit.
        let notches = (delta as f64 / 50.0).clamp(-1.5, 1.5);
        compare_reclamp(&r, |z, w, h, vw, vh| {
            compare::zoom_about(z, z.scale * 1.35f64.powf(notches), x as f64 * sf, y as f64 * sf, w, h, vw, vh)
        });
    });
    cb!(on_compare_pan, |r, dx: f32, dy: f32| {
        let sf = r.window.window().scale_factor() as f64;
        compare_reclamp(&r, |z, _, _, _, _| Zoom { cx: z.cx - dx as f64 * sf / z.scale, cy: z.cy - dy as f64 * sf / z.scale, ..z });
    });
    cb!(on_zoom_chosen, |r, m: i32| {
        {
            let mut ui = r.ui.borrow_mut();
            ui.full_zoom = m == 1;
            if let Some(&(ow, oh)) = ui.dims.get(&ui.index) {
                // Start 100 % on the crop's centre: that is what is being judged.
                let g = current_edits().geometry;
                let (fw, fh) = geometry::frame_dims(ow, oh, g.quarter_turns);
                let c = geometry::effective_crop(&g, ow, oh);
                ui.center = ((c.left + c.right) / 2.0 * fw, (c.top + c.bottom) / 2.0 * fh);
            }
        }
        push(&r);
        render(&r);
    });
    cb!(on_pan, |r, dx: f32, dy: f32| {
        let sf = r.window.window().scale_factor() as f64;
        {
            let mut ui = r.ui.borrow_mut();
            ui.center.0 -= dx as f64 * sf;
            ui.center.1 -= dy as f64 * sf;
        }
        push(&r);
        render(&r);
    });
    cb!(on_original_held, |r, held: bool| {
        r.ui.borrow_mut().holding = held;
        render(&r);
    });
    cb!(on_crop_drag, |r, handle: i32, dx: f32, dy: f32, phase: i32| crop_drag(&r, handle, dx as f64, dy as f64, phase));
    cb!(on_line_drawn, |r, x0: f32, y0: f32, x1: f32, y1: f32| {
        let Some(dims) = current_dims(&r) else { return };
        let g = current_edits().geometry;
        let (fw, fh) = geometry::frame_dims(dims.0, dims.1, g.quarter_turns);
        let proposal = straighten_by_line(x0 as f64 * fw, y0 as f64 * fh, x1 as f64 * fw, y1 as f64 * fh, g.angle_deg);
        r.ui.borrow_mut().line_angle = proposal;
        if proposal.is_none() {
            set_status(&r, "That line needs more than ±15° — draw along a horizon or a vertical edge.", true);
        }
        push(&r);
    });
    cb!(on_line_apply, |r| {
        let a = r.ui.borrow_mut().line_angle.take();
        r.window.set_line_tool(false);
        if let Some(a) = a {
            edit(&r, |e| e.geometry.angle_deg = a);
        }
    });
    cb!(on_line_cancel, |r| {
        r.ui.borrow_mut().line_angle = None;
        r.window.set_line_tool(false);
        push(&r);
    });

    cb!(on_turn, |r, dir: i32| edit(&r, |e| turn(e, dir)));
    cb!(on_flip, |r, axis: i32| edit(&r, |e| flip(e, axis)));
    cb!(on_angle_edited, |r, v: f32| edit(&r, |e| e.geometry.angle_deg = (v as f64).clamp(-15.0, 15.0)));
    cb!(on_auto_crop_toggled, |r, v: bool| edit(&r, |e| e.geometry.auto_crop = v));
    cb!(on_aspect_chosen, |r, i: i32| {
        let custom = r.ui.borrow().custom;
        let dims = current_dims(&r);
        // Typed custom values are literal; the preset chips orient.
        edit(&r, |e| {
            if i == 5 {
                set_aspect(e, aspect_for(i, custom), dims)
            } else {
                choose_aspect(e, aspect_for(i, custom), dims)
            }
        });
    });
    cb!(on_aspect_swap, |r| {
        let dims = current_dims(&r);
        edit(&r, |e| {
            let a = e.geometry.aspect.swapped();
            set_aspect(e, a, dims)
        });
    });
    cb!(on_custom_aspect_edited, |r, a: SharedString, b: SharedString| {
        let (Ok(cw), Ok(ch)) = (a.trim().parse::<f64>(), b.trim().parse::<f64>()) else { return };
        if cw <= 0.0 || ch <= 0.0 || !cw.is_finite() || !ch.is_finite() {
            return;
        }
        r.ui.borrow_mut().custom = (cw, ch);
        let dims = current_dims(&r);
        edit(&r, |e| set_aspect(e, Aspect::Ratio { w: cw, h: ch }, dims));
    });
    cb!(on_reset_framing, |r| {
        let d = session(|s| s.defaults.geometry).unwrap_or_default();
        edit(&r, |e| e.geometry = d);
    });

    cb!(on_adjust_edited, |r, which: i32, v: f32| edit(&r, |e| {
        let a = &mut e.adjustments;
        let v = v.clamp(-100.0, 100.0);
        match which {
            0 => a.temperature = v,
            1 => a.brightness = v,
            2 => a.contrast = v,
            3 => a.saturation = v,
            4 => a.shadows = v,
            5 => a.highlights = v,
            _ => a.auto = v.clamp(0.0, 100.0),
        }
    }));
    // A toggle: on at full strength, or off. The amount is then the slider's.
    // The first time, the model is fetched; Auto turns on when it arrives,
    // provided the user is still on the photo they clicked it for.
    cb!(on_auto_clicked, |r| {
        let on = session(|s| s.draft(r.ui.borrow().index).edits.adjustments.auto > 0.0).unwrap_or(false);
        if on || maple_export::adaint::is_installed() {
            edit(&r, |e| e.adjustments.auto = if on { 0.0 } else { 100.0 });
        } else if !super::auto_model::fetching() {
            let i = r.ui.borrow().index;
            set_status(&r, "Downloading the Auto model (2.5 MB, once)…", false);
            push(&r);
            super::auto_model::fetch(move |res| {
                let Some(r) = review() else { return };
                match res {
                    Ok(()) if r.ui.borrow().index == i => edit(&r, |e| e.adjustments.auto = 100.0),
                    Ok(()) => set_status(&r, "Auto model installed: click Auto to use it.", false),
                    Err(e) => set_status(&r, &e, true),
                }
                push(&r);
            });
        }
    });
    cb!(on_reset_adjustments, |r| edit(&r, |e| e.adjustments = Default::default()));

    cb!(on_denoise_edited, |r, v: f32| edit(&r, |e| e.enhancement.denoise = (v / 100.0).clamp(0.0, 1.0)));
    cb!(on_backend_chosen, |r, i: i32| edit(&r, |e| e.enhancement.backend = SrBackend::ALL[i.clamp(0, 3) as usize]));
    cb!(on_scale_chosen, |r, i: i32| edit(&r, |e| e.size.scale = SCALES[i.clamp(0, 2) as usize]));
    cb!(on_max_edge_edited, |r, t: SharedString| edit(&r, |e| e.size.max_edge = t.trim().parse::<u32>().ok().filter(|n| *n > 0)));
    cb!(on_sr_strength_edited, |r, v: f32| edit(&r, |e| e.enhancement.sr_strength = (v / 100.0).clamp(0.0, 1.0)));
    cb!(on_creativity_edited, |r, v: f32| edit(&r, |e| e.enhancement.kandinsky.creativity = v.round().clamp(0.0, 8.0) as u8));
    cb!(on_kandinsky_guard_edited, |r, v: f32| edit(&r, |e| e.enhancement.kandinsky.guard = v.max(0.0)));
    cb!(on_seedvr2_guard_auto_toggled, |r, auto: bool| edit(&r, |e| {
        let s = e.size.scale;
        e.enhancement.seedvr2.guard = if auto { None } else { Some(e.enhancement.seedvr2.effective_guard(s)) };
    }));
    cb!(on_seedvr2_guard_edited, |r, v: f32| edit(&r, |e| e.enhancement.seedvr2.guard = Some(v.max(0.0))));
    cb!(on_adaptive_toggled, |r, v: bool| edit(&r, |e| e.enhancement.adaptive = v));
    cb!(on_jpeg_repair_chosen, |r, i: i32| edit(&r, |e| e.enhancement.jpeg_repair = match i {
        0 => maple_export::JpegRepair::Auto,
        2 => maple_export::JpegRepair::Always,
        _ => maple_export::JpegRepair::Off,
    }));
    cb!(on_faces_toggled, |r, v: bool| edit(&r, |e| e.enhancement.faces = v));
    cb!(on_apply_to_remaining, |r| {
        let i = r.ui.borrow().index;
        let n = session_mut(|s| s.apply_to_remaining(i)).unwrap_or(0);
        schedule_save(&r);
        set_status(&r, &format!("Colour, enhancement and size applied to {n} unreviewed {}.", if n == 1 { "photo" } else { "photos" }), false);
        refresh_film_states(&r);
        push(&r);
    });

    cb!(on_go_to, |r, i: i32| go_to(&r, i.max(0) as usize));
    cb!(on_back, |r| {
        let i = r.ui.borrow().index;
        if i > 0 {
            go_to(&r, i - 1);
        }
    });
    cb!(on_skip, |r| {
        let i = r.ui.borrow().index;
        session_mut(|s| s.skip(i));
        schedule_save(&r);
        advance(&r, i);
    });
    cb!(on_reset_photo, |r| {
        let d = session(|s| s.defaults).unwrap_or_default();
        edit(&r, |e| *e = d);
    });
    cb!(on_primary, |r| primary(&r));
    cb!(on_save_close, |r| {
        super::with(|m| m.save());
        let _ = r.window.hide();
    });

    cb!(on_queue_pause_toggled, |r| {
        super::with(|m| m.state.queue.paused = !m.state.queue.paused);
        super::queue_changed();
        push(&r);
    });
    cb!(on_queue_retry_failed, |r| {
        let n = super::with(|m| m.state.queue.retry_failed());
        set_status(&r, &format!("Retrying {n} failed {}.", if n == 1 { "export" } else { "exports" }), false);
        super::queue_changed();
    });
    cb!(on_queue_cancel_pending, |r| {
        let n = super::with(|m| m.state.queue.cancel_pending());
        set_status(&r, &format!("Cancelled {n} queued {}; finished files are kept.", if n == 1 { "export" } else { "exports" }), false);
        super::queue_changed();
    });
    cb!(on_queue_open_folder, |r| {
        let _ = &r;
        super::open_destination();
    });

    r.window.window().on_close_requested(|| {
        super::with(|m| m.save());
        slint::CloseRequestResponse::HideWindow
    });
}

// ── Edits ─────────────────────────────────────────────────────────

fn current_edits() -> Edits {
    let i = review().map_or(0, |r| r.ui.borrow().index);
    session(|s| s.draft(i).edits).unwrap_or_default()
}

fn current_dims(r: &Review) -> Option<(f64, f64)> {
    let ui = r.ui.borrow();
    ui.dims.get(&ui.index).copied()
}

/// Change the current photo's draft, then repaint and re-render.
fn edit(r: &Rc<Review>, f: impl FnOnce(&mut Edits)) {
    let i = r.ui.borrow().index;
    session_mut(|s| {
        let mut e = s.draft(i).edits;
        f(&mut e);
        s.set_edits(i, e);
        s.mark_reviewed(i);
    });
    r.ui.borrow_mut().status = (String::new(), false);
    schedule_save(r);
    refresh_film_state(r, i);
    push(r);
    render(r);
}

/// Save at most twice a second while sliders move.
fn schedule_save(r: &Rc<Review>) {
    r.save_timer.start(TimerMode::SingleShot, Duration::from_millis(500), || super::with(|m| m.save()));
}

/// A quarter turn of what is on screen. The crop turns with the image; a
/// single flip swaps axes, because turning a mirrored image equals
/// mirroring the turned one about the other axis.
pub(crate) fn turn(e: &mut Edits, dir: i32) {
    let g = &mut e.geometry;
    let c = g.crop;
    if dir > 0 {
        g.quarter_turns = (g.quarter_turns + 1) % 4;
        g.crop = CropRect { left: 1.0 - c.bottom, top: c.left, right: 1.0 - c.top, bottom: c.right };
    } else {
        g.quarter_turns = (g.quarter_turns + 3) % 4;
        g.crop = CropRect { left: c.top, top: 1.0 - c.right, right: c.bottom, bottom: 1.0 - c.left };
    }
    if g.flip_h != g.flip_v {
        std::mem::swap(&mut g.flip_h, &mut g.flip_v);
    }
    // The crop turned with the image, so a fixed ratio turns with it.
    g.aspect = g.aspect.swapped();
}

/// Mirror what is on screen. The crop mirrors with it and the straighten
/// angle changes sign, because a mirrored clockwise tilt is anticlockwise.
pub(crate) fn flip(e: &mut Edits, axis: i32) {
    let g = &mut e.geometry;
    let c = g.crop;
    if axis == 0 {
        g.flip_h = !g.flip_h;
        g.crop = CropRect { left: 1.0 - c.right, right: 1.0 - c.left, ..c };
    } else {
        g.flip_v = !g.flip_v;
        g.crop = CropRect { top: 1.0 - c.bottom, bottom: 1.0 - c.top, ..c };
    }
    g.angle_deg = -g.angle_deg;
}

fn aspect_for(i: i32, custom: (f64, f64)) -> Aspect {
    match i {
        1 => Aspect::Original,
        2 => Aspect::Ratio { w: 1.0, h: 1.0 },
        3 => Aspect::Ratio { w: 4.0, h: 5.0 },
        4 => Aspect::Ratio { w: 3.0, h: 2.0 },
        5 => Aspect::Ratio { w: custom.0, h: custom.1 },
        _ => Aspect::Free,
    }
}

fn aspect_index(a: Aspect) -> i32 {
    match a {
        Aspect::Free => 0,
        Aspect::Original => 1,
        // A chip lights in either orientation: 5:4 is "4:5", swapped.
        Aspect::Ratio { w, h } if w == h => 2,
        Aspect::Ratio { w, h } if (w, h) == (4.0, 5.0) || (w, h) == (5.0, 4.0) => 3,
        Aspect::Ratio { w, h } if (w, h) == (3.0, 2.0) || (w, h) == (2.0, 3.0) => 4,
        Aspect::Ratio { .. } => 5,
    }
}

/// Choose a ratio chip: oriented to the crop already drawn, so "4:5" on a
/// landscape crop starts as 5:4 and **Swap** reaches the other one.
fn choose_aspect(e: &mut Edits, a: Aspect, dims: Option<(f64, f64)>) {
    let a = match dims {
        Some((ow, oh)) => {
            let (fw, fh) = geometry::frame_dims(ow, oh, e.geometry.quarter_turns);
            let c = geometry::effective_crop(&e.geometry, ow, oh);
            a.oriented_to(c.width() * fw, c.height() * fh)
        }
        None => a,
    };
    set_aspect(e, a, dims);
}

fn set_aspect(e: &mut Edits, a: Aspect, dims: Option<(f64, f64)>) {
    e.geometry.aspect = a;
    if let Some((ow, oh)) = dims {
        e.geometry.crop = constrain(e.geometry.crop, a, ow, oh, e.geometry.quarter_turns);
    }
}

fn crop_drag(r: &Rc<Review>, handle: i32, dx: f64, dy: f64, phase: i32) {
    let Some((ow, oh)) = current_dims(r) else { return };
    let g = current_edits().geometry;
    if phase == 0 {
        // Drag from what is drawn: the effective crop.
        r.ui.borrow_mut().drag_start = Some(geometry::effective_crop(&g, ow, oh));
        return;
    }
    let Some(start) = r.ui.borrow().drag_start else { return };
    let c = drag_crop(start, handle, dx, dy, g.aspect, ow, oh, g.quarter_turns);
    if phase == 2 {
        r.ui.borrow_mut().drag_start = None;
    }
    edit(r, |e| e.geometry.crop = c);
}

// ── Navigation and submission ────────────────────────────────────

fn go_to(r: &Rc<Review>, i: usize) {
    let len = session(|s| s.len()).unwrap_or(0);
    if len == 0 {
        return;
    }
    let i = i.min(len - 1);
    session_mut(|s| s.position = i);
    {
        let mut ui = r.ui.borrow_mut();
        ui.index = i;
        ui.full_zoom = false;
        ui.line_angle = None;
        ui.drag_start = None;
        ui.error.clear();
        ui.loading = !ui.dims.contains_key(&i);
    }
    // A comparison is about one photo's export.
    compare_close(r);
    r.window.set_line_tool(false);
    r.window.set_preview(Image::default());
    for k in 0..r.film.row_count() {
        if let Some(mut it) = r.film.row_data(k) {
            let cur = it.index as usize == i;
            if it.current != cur {
                it.current = cur;
                r.film.set_row_data(k, it);
            }
        }
    }
    r.window.set_current_index(i as i32);
    push(r);
    render(r);
}

/// Move on from `i`: to the next photo, or finish after the last.
fn advance(r: &Rc<Review>, i: usize) {
    let len = session(|s| s.len()).unwrap_or(0);
    if i + 1 < len {
        go_to(r, i + 1);
    } else {
        finish(r);
    }
}

fn finish(r: &Rc<Review>) {
    let c = super::with(|m| m.state.queue.counts());
    set_status(
        r,
        &format!("All photos handled — {} saved, {} in progress, {} failed.", c.saved, c.active(), c.failed),
        false,
    );
    r.window.set_queue_open(true);
    push(r);
}

/// What the primary button would do for the current photo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Primary {
    Submit { finish: bool },
    Replace,
    NewVersion,
    /// Already submitted and unchanged: just move on.
    Next { finish: bool },
}

fn primary_action(i: usize) -> Primary {
    super::with(|m| {
        let Some(s) = m.state.session.as_ref() else { return Primary::Next { finish: true } };
        let last = i + 1 >= s.len();
        let job = s.jobs_for(i).last().and_then(|id| m.state.queue.get(*id));
        match job {
            None => Primary::Submit { finish: last },
            Some(j) if j.state == JobState::Cancelled => Primary::Submit { finish: last },
            Some(j) if j.edits == s.draft(i).edits => Primary::Next { finish: last },
            Some(j) if j.state == JobState::Queued => Primary::Replace,
            Some(_) => Primary::NewVersion,
        }
    })
}

/// Why the current draft cannot be submitted, if anything.
fn blocker(r: &Review, e: &Edits) -> Option<String> {
    if let Some((ow, oh)) = current_dims(r)
        && !geometry::is_valid(&e.geometry, ow, oh) {
            return Some("The crop shows empty corners — turn on Auto-crop or shrink the crop.".into());
        }
    if e.enhancement.needs_worker() {
        match super::enhance::locate() {
            None => return Some(super::enhance::not_installed_message()),
            Some(env) => {
                for f in env.check(&e.enhancement) {
                    if let maple_export::enhance_env::Readiness::Missing(m) = f {
                        return Some(m);
                    }
                }
            }
        }
    }
    None
}

fn primary(r: &Rc<Review>) {
    {
        let mut ui = r.ui.borrow_mut();
        if ui.last_submit.is_some_and(|t| t.elapsed() < DOUBLE_CLICK) {
            return;
        }
        ui.last_submit = Some(Instant::now());
    }
    let i = r.ui.borrow().index;
    let action = primary_action(i);
    let mode = match action {
        Primary::Next { finish } => {
            if finish { finish_or_next(r, i) } else { go_to(r, i + 1) }
            return;
        }
        Primary::Submit { .. } => Resubmit::No,
        Primary::Replace => Resubmit::ReplaceQueued,
        Primary::NewVersion => Resubmit::NewVersion,
    };
    let e = current_edits();
    if let Some(why) = blocker(r, &e) {
        set_status(r, &why, true);
        push(r);
        return;
    }
    let result = super::with(|m| {
        let Some(s) = m.state.session.as_mut() else { return Err("no export session".to_owned()) };
        let r = m.state.queue.submit(s, i, mode, |p| p.exists()).map_err(|e: SubmitError| e.to_string());
        m.save();
        r
    });
    match result {
        Ok(id) => {
            let dest = super::with(|m| m.state.queue.get(id).map(|j| j.destination.clone()));
            let name = dest.and_then(|d| d.file_name().map(|n| n.to_string_lossy().into_owned())).unwrap_or_default();
            set_status(r, &format!("Queued as {name}"), false);
            super::queue_changed();
            refresh_film_state(r, i);
            match action {
                Primary::Submit { finish: true } => finish(r),
                Primary::Submit { finish: false } => advance(r, i),
                _ => push(r),
            }
        }
        Err(e) => {
            // The draft stays open; say why.
            set_status(r, &e, true);
            push(r);
        }
    }
}

fn finish_or_next(r: &Rc<Review>, i: usize) {
    let len = session(|s| s.len()).unwrap_or(0);
    if i + 1 < len { go_to(r, i + 1) } else { finish(r) }
}

fn set_status(r: &Review, text: &str, error: bool) {
    r.ui.borrow_mut().status = (text.to_owned(), error);
}

// ── Preview ───────────────────────────────────────────────────────

/// Where the frame and the rendered image go in the preview area.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Layout {
    pub frame: (f64, f64, f64, f64),
    pub img: (f64, f64, f64, f64),
    pub view: View,
    pub out: (u32, u32),
    pub full: bool,
}

/// Lay out the frame `fw × fh` (frame px) in an `aw × ah` logical area.
pub(crate) fn layout(fw: f64, fh: f64, aw: f64, ah: f64, sf: f64, full_zoom: bool, center: (f64, f64)) -> Layout {
    if !full_zoom {
        let k = ((aw - 2.0 * PAD) / fw).min((ah - 2.0 * PAD) / fh).max(1e-6);
        let (w, h) = (fw * k, fh * k);
        let (x, y) = ((aw - w) / 2.0, (ah - h) / 2.0);
        let out = ((w * sf).round().max(1.0) as u32, (h * sf).round().max(1.0) as u32);
        return Layout {
            frame: (x, y, w, h),
            img: (x, y, w, h),
            view: View { x0: 0.0, y0: 0.0, x1: fw, y1: fh },
            out,
            full: out.0.max(out.1) > 2048,
        };
    }
    // 100 %: one source pixel per physical pixel.
    let k = 1.0 / sf;
    let (cx, cy) = (center.0.clamp(0.0, fw), center.1.clamp(0.0, fh));
    let (hw, hh) = (aw / 2.0 / k, ah / 2.0 / k);
    Layout {
        frame: (aw / 2.0 - cx * k, ah / 2.0 - cy * k, fw * k, fh * k),
        img: (0.0, 0.0, aw, ah),
        view: View { x0: cx - hw, y0: cy - hh, x1: cx + hw, y1: cy + hh },
        out: ((aw * sf).round().max(1.0) as u32, (ah * sf).round().max(1.0) as u32),
        full: true,
    }
}

fn current_layout(r: &Review) -> Option<Layout> {
    let (dims, area, full, center, sf) = {
        let ui = r.ui.borrow();
        (ui.dims.get(&ui.index).copied()?, ui.area, ui.full_zoom, ui.center, r.window.window().scale_factor() as f64)
    };
    let (aw, ah) = if area.0 > 0 && area.1 > 0 {
        (area.0 as f64, area.1 as f64)
    } else {
        // Nothing reported yet: fall back to most of the window.
        let s = r.window.window().size().to_logical(sf as f32);
        ((s.width as f64 - 360.0).max(200.0), (s.height as f64 - 220.0).max(200.0))
    };
    let g = current_edits().geometry;
    let (fw, fh) = geometry::frame_dims(dims.0, dims.1, g.quarter_turns);
    Some(layout(fw, fh, aw, ah, sf, full, center))
}

fn render(r: &Rc<Review>) {
    let Some(src) = ({
        let i = r.ui.borrow().index;
        session(|s| s.sources.get(i).cloned()).flatten()
    }) else {
        return;
    };
    let (i, holding) = {
        let ui = r.ui.borrow();
        (ui.index, ui.holding)
    };
    let e = current_edits();
    let preload = session(|s| s.sources.get(i + 1).cloned().map(|p| (i + 1, p))).flatten();
    let view = current_layout(r).map(|l| (l.view, l.out.0, l.out.1, l.full));
    let seq = {
        let mut ui = r.ui.borrow_mut();
        ui.seq += 1;
        ui.seq
    };
    r.preview.request(Request {
        seq,
        index: i,
        source: src,
        geometry: e.geometry,
        adjustments: (!holding).then_some(e.adjustments),
        view,
        preload,
    });
}

/// Whether a reply may reach the screen: only one for the photo now shown,
/// and no older than the last request made for it. Everything the window
/// displays about a photo is read from the session at that same index, so
/// this one rule is what keeps filename, controls and pixels in step.
pub(crate) fn is_current(shown: usize, latest: u64, index: usize, seq: u64) -> bool {
    index == shown && seq >= latest
}

fn on_reply(r: &Rc<Review>, reply: Reply) {
    match reply {
        Reply::Failed { seq, index, error } => {
            let mut ui = r.ui.borrow_mut();
            if !is_current(ui.index, ui.seq, index, seq) {
                return;
            }
            ui.loading = false;
            ui.error = format!("Could not load this photo: {error}");
            drop(ui);
            push(r);
        }
        Reply::Rendered { seq, index, dims, image } => {
            let first = {
                let mut ui = r.ui.borrow_mut();
                let first = ui.dims.insert(index, dims).is_none();
                if index != ui.index {
                    return; // stale: the user has moved on
                }
                ui.loading = false;
                first
            };
            if first {
                // Now the frame size is known: lay out and draw properly.
                push(r);
                render(r);
                return;
            }
            if !is_current(r.ui.borrow().index, r.ui.borrow().seq, index, seq) {
                return; // a newer render is on its way
            }
            if let Some(img) = image {
                let buf = SharedPixelBuffer::<Rgb8Pixel>::clone_from_slice(img.as_raw(), img.width(), img.height());
                r.window.set_preview(Image::from_rgb8(buf));
            }
            push(r);
        }
    }
}

// ── Compare export with original ──────────────────────────────────

/// The view's size in physical px.
fn compare_view_px(r: &Review) -> (f64, f64) {
    let sf = r.window.window().scale_factor() as f64;
    let area = r.ui.borrow().area;
    let (aw, ah) = if area.0 > 0 && area.1 > 0 {
        (area.0 as f64, area.1 as f64)
    } else {
        let s = r.window.window().size().to_logical(sf as f32);
        ((s.width as f64 - 360.0).max(200.0), (s.height as f64 - 220.0).max(200.0))
    };
    (aw * sf, ah * sf)
}

/// Open the compare view on the current photo's saved export, drawn
/// against the source through the job's own (frozen) geometry.
fn compare_open(r: &Rc<Review>) {
    let i = r.ui.borrow().index;
    let job = super::with(|m| {
        let s = m.state.session.as_ref()?;
        let j = s.jobs_for(i).last().and_then(|id| m.state.queue.get(*id))?;
        (j.state == JobState::Saved).then(|| (j.source.clone(), j.edits.geometry, j.destination.clone()))
    });
    let Some((source, geometry, export)) = job else { return };
    let token = {
        let mut ui = r.ui.borrow_mut();
        ui.compare_token += 1;
        ui.holding = false;
        ui.line_angle = None;
        let token = ui.compare_token;
        ui.compare = Some(CompareUi { token, dims: None, zoom: Zoom { scale: 1.0, cx: 0.0, cy: 0.0 }, seq: 0 });
        token
    };
    let w = &r.window;
    w.set_holding_original(false);
    w.set_line_tool(false);
    w.set_compare_export(Image::default());
    w.set_compare_original(Image::default());
    w.set_compare_showing_original(false);
    w.set_compare_info("".into());
    w.set_compare_status("Loading the export and its original…".into());
    w.set_compare_open(true);
    r.compare.open(compare::Open { token, source, geometry, export });
    push(r);
}

fn compare_close(r: &Rc<Review>) {
    if r.ui.borrow_mut().compare.take().is_none() {
        return;
    }
    r.compare.close();
    let w = &r.window;
    w.set_compare_open(false);
    w.set_compare_showing_original(false);
    w.set_compare_export(Image::default());
    w.set_compare_original(Image::default());
}

/// Change the compare view (`f` gets the zoom, the export size and the view
/// size), clamp it, and ask for both images at the new view.
fn compare_reclamp(r: &Rc<Review>, f: impl FnOnce(Zoom, u32, u32, f64, f64) -> Zoom) {
    let (vw, vh) = compare_view_px(r);
    let sf = r.window.window().scale_factor() as f64;
    let req = {
        let mut ui = r.ui.borrow_mut();
        let Some(c) = ui.compare.as_mut() else { return };
        let Some((w, h)) = c.dims else { return };
        c.zoom = compare::clamp(f(c.zoom, w, h, vw, vh), w, h, vw, vh);
        c.seq += 1;
        let (view, out_w, out_h) = compare::region(c.zoom, w, h, vw, vh);
        let fit = compare::fit_scale(w, h, vw, vh);
        let mode = if (c.zoom.scale - fit).abs() < 1e-6 { 0 } else if (c.zoom.scale - 1.0).abs() < 1e-6 { 1 } else { 2 };
        let info = format!("{w} × {h} px · {:.0} %", c.zoom.scale * 100.0);
        (compare::ViewReq { token: c.token, seq: c.seq, view, out_w, out_h }, mode, info)
    };
    let (req, mode, info) = req;
    let w = &r.window;
    w.set_compare_zoom_mode(mode);
    w.set_compare_info(info.into());
    // Size the image for what is coming, so a slow render shows the last
    // one stretched to place rather than jumping when it lands.
    w.set_compare_img_w(req.out_w as f32 / sf as f32);
    w.set_compare_img_h(req.out_h as f32 / sf as f32);
    r.compare.view(req);
}

fn on_compare_reply(r: &Rc<Review>, reply: CompareReply) {
    let current = |token: u64| r.ui.borrow().compare.as_ref().map(|c| c.token) == Some(token);
    match reply {
        CompareReply::Failed { token, error } => {
            if current(token) {
                r.window.set_compare_status(error.into());
            }
        }
        CompareReply::Opened { token, w, h } => {
            if !current(token) {
                return;
            }
            if let Some(c) = r.ui.borrow_mut().compare.as_mut() {
                c.dims = Some((w, h));
            }
            compare_reclamp(r, |_, w, h, vw, vh| compare::fit(w, h, vw, vh));
        }
        CompareReply::Rendered { token, seq, export, original } => {
            let latest = r.ui.borrow().compare.as_ref().filter(|c| c.token == token).map(|c| c.seq);
            if latest.is_none_or(|l| seq < l) {
                return;
            }
            let img = |i: &image::RgbImage| {
                Image::from_rgb8(SharedPixelBuffer::<Rgb8Pixel>::clone_from_slice(i.as_raw(), i.width(), i.height()))
            };
            let w = &r.window;
            w.set_compare_export(img(&export));
            w.set_compare_original(img(&original));
            w.set_compare_status("".into());
        }
    }
}

// ── Film strip ────────────────────────────────────────────────────

fn rebuild_film(r: &Rc<Review>) {
    let sources = session(|s| s.sources.clone()).unwrap_or_default();
    let items: Vec<FilmItem> = (0..sources.len())
        .map(|i| FilmItem { index: i as i32, image: Image::default(), loaded: false, state: 0, current: false })
        .collect();
    r.film.set_vec(items);
    refresh_film_states(r);

    // Thumbnails from the library's cache, off the UI thread.
    let Some(cache) = super::with(|m| m.thumbs.clone()) else { return };
    let session_id = session(|s| s.id.clone()).unwrap_or_default();
    let weak = r.window.as_weak();
    std::thread::spawn(move || {
        for (i, src) in sources.iter().enumerate() {
            let Some(hash) = preview::parse_hash(&src.hash) else { continue };
            let Some(webp) = cache.get(&hash) else { continue };
            let Ok((rgb, w, h)) = crate::thumbnail::decode_webp_rgb(&webp) else { continue };
            let sid = session_id.clone();
            let ok = weak.upgrade_in_event_loop(move |_| {
                let Some(r) = review() else { return };
                if session(|s| s.id.clone()).as_deref() != Some(sid.as_str()) {
                    return;
                }
                if let Some(mut it) = r.film.row_data(i) {
                    let buf = SharedPixelBuffer::<Rgb8Pixel>::clone_from_slice(&rgb, w, h);
                    it.image = Image::from_rgb8(buf);
                    it.loaded = true;
                    r.film.set_row_data(i, it);
                }
            });
            if ok.is_err() {
                return;
            }
        }
    });
}

fn film_state(s: &Session, q: &maple_export::JobQueue, i: usize) -> i32 {
    if let Some(j) = s.jobs_for(i).last().and_then(|id| q.get(*id)) {
        return match j.state {
            JobState::Queued => 1,
            JobState::Running => 2,
            JobState::Saved => 3,
            JobState::Failed => 4,
            JobState::Cancelled => 6,
        };
    }
    if s.skipped.contains(&i) {
        return 5;
    }
    if s.drafts.get(&i).is_some_and(|d| d.edits != s.defaults) {
        return 7;
    }
    0
}

fn refresh_film_state(r: &Review, i: usize) {
    let st = super::with(|m| m.state.session.as_ref().map(|s| film_state(s, &m.state.queue, i)));
    if let (Some(st), Some(mut it)) = (st, r.film.row_data(i))
        && it.state != st {
            it.state = st;
            r.film.set_row_data(i, it);
        }
}

fn refresh_film_states(r: &Review) {
    for i in 0..r.film.row_count() {
        refresh_film_state(r, i);
    }
}

// ── Push ──────────────────────────────────────────────────────────

fn format_name(fmt: maple_export::OutputFormat, quality: u8) -> String {
    if fmt.uses_quality() { format!("{} {quality}", fmt.label()) } else { fmt.label().to_owned() }
}

fn push(r: &Rc<Review>) {
    let w = &r.window;
    let (i, status, loading, error, line_angle, full_zoom, dims) = {
        let ui = r.ui.borrow();
        (ui.index, ui.status.clone(), ui.loading, ui.error.clone(), ui.line_angle, ui.full_zoom, ui.dims.get(&ui.index).copied())
    };
    let Some((name, len, src_name, e, output, photo_status, remaining, can_compare)) = super::with(|m| {
        let s = m.state.session.as_ref()?;
        let src = s.sources.get(i)?;
        let e = s.draft(i).edits;
        let job = s.jobs_for(i).last().and_then(|id| m.state.queue.get(*id));
        let file = |j: &maple_export::Job| j.destination.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let photo_status = match job {
            Some(j) => match j.state {
                JobState::Queued => format!("Queued as {}", file(j)),
                JobState::Running => format!("Exporting{} · {}", j.stage.as_deref().map(|s| format!(" ({s})")).unwrap_or_default(), file(j)),
                JobState::Saved => format!("Saved as {}", file(j)),
                JobState::Failed => format!("Failed: {}", j.error.clone().unwrap_or_default()),
                JobState::Cancelled => "Cancelled".to_owned(),
            },
            None if s.skipped.contains(&i) => "Skipped".to_owned(),
            None => String::new(),
        };
        let remaining = (i + 1..s.len()).filter(|k| !s.submitted.contains_key(k) && !s.draft(*k).reviewed).count();
        let can_compare = job.is_some_and(|j| j.state == JobState::Saved);
        Some((s.collection_name.clone(), s.len(), src.filename.clone(), e, s.output.clone(), photo_status, remaining, can_compare))
    }) else {
        return;
    };
    let counts = super::with(|m| m.state.queue.counts());
    let paused = super::with(|m| m.state.queue.paused);

    w.set_collection_name(name.into());
    let width = len.to_string().len().max(2);
    w.set_position_label(format!("{:0width$} / {:0width$}", i + 1, len).into());
    w.set_filename(src_name.into());
    w.set_photo_status(photo_status.into());
    w.set_can_compare(can_compare);
    w.set_queue_label(super::queue_summary(counts).into());
    w.set_queue_paused(paused);
    w.set_queue_has_failed(counts.failed > 0);

    w.set_loading(loading);
    w.set_error_text(error.into());
    w.set_preview_label(
        if e.enhancement.needs_worker() { "Editing preview · AI pending" } else { "Editing preview" }.into(),
    );
    w.set_zoom_mode(if full_zoom { 1 } else { 0 });

    let g = e.geometry;
    if let (Some((ow, oh)), Some(l)) = (dims, current_layout(r)) {
        let c = geometry::effective_crop(&g, ow, oh);
        w.set_frame_x(l.frame.0 as f32);
        w.set_frame_y(l.frame.1 as f32);
        w.set_frame_w(l.frame.2 as f32);
        w.set_frame_h(l.frame.3 as f32);
        w.set_img_x(l.img.0 as f32);
        w.set_img_y(l.img.1 as f32);
        w.set_img_w(l.img.2 as f32);
        w.set_img_h(l.img.3 as f32);
        w.set_crop_l(c.left as f32);
        w.set_crop_t(c.top as f32);
        w.set_crop_r(c.right as f32);
        w.set_crop_b(c.bottom as f32);
        w.set_crop_valid(geometry::is_valid(&g, ow, oh));
        let (ow2, oh2) = geometry::output_size(&g, &e.size, ow, oh);
        w.set_output_label(format!("{ow2} × {oh2} px · {}", format_name(output.format, output.quality)).into());
    } else {
        w.set_output_label(format!("— × — px · {}", format_name(output.format, output.quality)).into());
    }
    w.set_line_proposal(line_angle.map(|a| format!("{a:+.2}°")).unwrap_or_default().into());

    w.set_angle(g.angle_deg as f32);
    w.set_auto_crop(g.auto_crop);
    w.set_flip_h(g.flip_h);
    w.set_flip_v(g.flip_v);
    w.set_aspect_index(aspect_index(g.aspect));
    w.set_aspect_swappable(matches!(g.aspect, Aspect::Ratio { w, h } if w != h));
    if let Aspect::Ratio { w: cw, h: ch } = g.aspect
        && aspect_index(g.aspect) == 5 {
            w.set_custom_w(format!("{cw}").into());
            w.set_custom_h(format!("{ch}").into());
        }

    let a = e.adjustments;
    w.set_temperature(a.temperature);
    w.set_brightness(a.brightness);
    w.set_contrast(a.contrast);
    w.set_saturation(a.saturation);
    w.set_shadows(a.shadows);
    w.set_highlights(a.highlights);
    w.set_auto_amount(a.auto);

    let en = e.enhancement;
    w.set_ai_available(super::ai_available());
    w.set_denoise((en.denoise * 100.0).round());
    w.set_backend_index(SrBackend::ALL.iter().position(|b| *b == en.backend).unwrap_or(0) as i32);
    w.set_scale_index(SCALES.iter().position(|s| *s == e.size.scale).unwrap_or(0) as i32);
    w.set_max_edge(e.size.max_edge.map(|n| n.to_string()).unwrap_or_default().into());
    w.set_sr_strength((en.sr_strength * 100.0).round());
    w.set_creativity(en.kandinsky.creativity as f32);
    w.set_kandinsky_guard(en.kandinsky.guard);
    w.set_seedvr2_guard_auto(en.seedvr2.guard.is_none());
    w.set_seedvr2_guard(en.seedvr2.effective_guard(e.size.scale));
    w.set_adaptive(en.adaptive);
    w.set_jpeg_repair(match en.jpeg_repair {
        maple_export::JpegRepair::Auto => 0,
        maple_export::JpegRepair::Off => 1,
        maple_export::JpegRepair::Always => 2,
    });
    w.set_faces(en.faces);
    w.set_backend_note(
        match en.backend {
            SrBackend::Off if e.size.scale > 1.0 => "Off: plain Lanczos resize, no model.".to_owned(),
            SrBackend::Off => String::new(),
            SrBackend::RealEsrgan => "Runs after you submit. Fast and faithful.".to_owned(),
            SrBackend::SeedVr2 => format!(
                "Generative — can invent detail. Runs at 1× too. Guard {:.1} px; 0 disables the frequency blend.",
                en.seedvr2.effective_guard(e.size.scale)
            ),
            SrBackend::Kandinsky => "Generative — can invent detail. Runs at 1× too. Guard 0 disables the frequency blend.".to_owned(),
        }
        .into(),
    );

    let action = primary_action(i);
    let block = blocker(r, &e);
    w.set_primary_label(
        match action {
            Primary::Submit { finish: false } => "Export & Next →",
            Primary::Submit { finish: true } => "Export & Finish",
            Primary::Replace => "Replace queued export",
            Primary::NewVersion => "Export new version",
            Primary::Next { finish: false } => "Next →",
            Primary::Next { finish: true } => "Finish",
        }
        .into(),
    );
    let blocks = block.is_some() && !matches!(action, Primary::Next { .. });
    w.set_primary_enabled(!blocks && dims.is_some());
    let (st_text, st_err) = match (&status.0, block) {
        (t, Some(b)) if t.is_empty() && !matches!(action, Primary::Next { .. }) => (b, true),
        _ => status,
    };
    w.set_status_text(st_text.into());
    w.set_status_error(st_err);
    w.set_can_back(i > 0);
    w.set_can_skip(true);
    w.set_remaining_count(remaining as i32);
    w.set_current_index(i as i32);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_layout_centres_the_frame() {
        let l = layout(4000.0, 3000.0, 832.0, 632.0, 1.0, false, (0.0, 0.0));
        assert_eq!(l.frame, (16.0, 16.0, 800.0, 600.0));
        assert_eq!(l.out, (800, 600));
        assert!(!l.full);
    }

    #[test]
    fn full_zoom_is_one_pixel_per_pixel() {
        let l = layout(4000.0, 3000.0, 800.0, 600.0, 2.0, true, (2000.0, 1500.0));
        assert_eq!(l.out, (1600, 1200));
        assert_eq!(l.view, View { x0: 1200.0, y0: 900.0, x1: 2800.0, y1: 2100.0 });
        assert!(l.full);
    }

    #[test]
    fn four_turns_restore_the_crop_and_flips() {
        let mut e = Edits::default();
        e.geometry.crop = CropRect { left: 0.1, top: 0.2, right: 0.5, bottom: 0.9 };
        e.geometry.flip_h = true;
        let orig = e;
        for _ in 0..4 {
            turn(&mut e, 1);
        }
        assert_eq!(e.geometry.quarter_turns, 0);
        assert_eq!(e.geometry.flip_h, orig.geometry.flip_h);
        for (a, b) in [(e.geometry.crop.left, 0.1), (e.geometry.crop.top, 0.2), (e.geometry.crop.right, 0.5), (e.geometry.crop.bottom, 0.9)] {
            assert!((a - b).abs() < 1e-12);
        }
        turn(&mut e, 1);
        turn(&mut e, -1);
        let (a, b) = (e.geometry.crop, orig.geometry.crop);
        assert!((a.left - b.left).abs() + (a.top - b.top).abs() + (a.right - b.right).abs() + (a.bottom - b.bottom).abs() < 1e-12);
        assert_eq!((e.geometry.quarter_turns, e.geometry.flip_h, e.geometry.flip_v), (0, true, false));
    }

    #[test]
    fn a_turn_keeps_the_same_pixels_in_the_crop() {
        // A crop around one feature must still surround it after a turn:
        // check through the full inverse map.
        let (ow, oh) = (400.0, 300.0);
        let mut e = Edits::default();
        e.geometry.crop = CropRect { left: 0.6, top: 0.1, right: 0.9, bottom: 0.4 };
        let centre = |e: &Edits| {
            let (w, h) = geometry::crop_size(&e.geometry, ow, oh);
            geometry::inverse_map(&e.geometry, ow, oh, w, h).apply(w as f64 / 2.0, h as f64 / 2.0)
        };
        let before = centre(&e);
        turn(&mut e, 1);
        let after = centre(&e);
        assert!((before.0 - after.0).abs() < 1.0 && (before.1 - after.1).abs() < 1.0, "{before:?} {after:?}");
        // The same must hold for a turn applied on top of a mirror.
        flip(&mut e, 0);
        let before = centre(&e);
        turn(&mut e, -1);
        let after = centre(&e);
        assert!((before.0 - after.0).abs() < 1.0 && (before.1 - after.1).abs() < 1.0, "{before:?} {after:?}");
        flip(&mut e, 0);
        let flipped = centre(&e);
        assert!((before.0 - flipped.0).abs() < 1.0 && (before.1 - flipped.1).abs() < 1.0);
    }

    /// Step 4's check: walk a session faster than a slow decoder can keep
    /// up, with a different draft on every photo, and require that whatever
    /// reaches the screen belongs to the photo shown at that moment and was
    /// rendered with that photo's own draft.
    #[test]
    fn rapid_navigation_over_a_slow_decoder_never_shows_another_draft() {
        use super::super::preview::{Loader, PreviewService, Reply, Request};
        use maple_export::SourceRef;
        use std::sync::{mpsc, Arc};
        use std::time::Duration;

        let n = 12usize;
        let src = |i: usize| SourceRef {
            image_id: i as i64,
            hash: String::new(),
            path: format!("/p/{i}.jpg").into(),
            raw_path: None,
            filename: format!("IMG_{i:04}.jpg"),
            remote: false,
            origin_device: None,
            taken_at: None,
            width: None,
            height: None,
            orientation: 1,
        };
        // Each photo is a flat grey whose level is its index, 60×40.
        let loader: Loader = Arc::new(|s: &SourceRef| {
            std::thread::sleep(Duration::from_millis(40));
            let v = (s.image_id as u8) * 10 + 5;
            Ok(image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(60, 40, image::Rgb([v, v, v]))))
        });
        // Odd photos are drafted with a quarter turn, so a reply rendered
        // with the wrong draft has the wrong shape.
        let draft = |i: usize| {
            let mut e = Edits::default();
            if i % 2 == 1 {
                turn(&mut e, 1);
            }
            e
        };
        let (tx, rx) = mpsc::channel();
        let svc = PreviewService::start(loader, move |r| {
            let _ = tx.send(r);
        });

        let (mut shown, mut seq) = (0usize, 0u64);
        let request = |shown: usize, seq: &mut u64| {
            *seq += 1;
            let e = draft(shown);
            let (w, h) = if e.geometry.quarter_turns % 2 == 1 { (40, 60) } else { (60, 40) };
            svc.request(Request {
                seq: *seq,
                index: shown,
                source: src(shown),
                geometry: e.geometry,
                adjustments: Some(e.adjustments),
                view: Some((View { x0: 0.0, y0: 0.0, x1: w as f64, y1: h as f64 }, w, h, false)),
                preload: Some((shown + 1, src(shown + 1))),
            });
        };
        let mut accepted = 0;
        let mut check = |shown: usize, seq: u64, r: Reply| {
            if let Reply::Rendered { seq: s, index, image: Some(img), .. } = r {
                if is_current(shown, seq, index, s) {
                    accepted += 1;
                    let level = img.get_pixel(img.width() / 2, img.height() / 2)[0];
                    assert_eq!(level, shown as u8 * 10 + 5, "pixels of another photo on screen");
                    let tall = img.height() > img.width();
                    assert_eq!(tall, shown % 2 == 1, "rendered with another photo's draft");
                }
            }
        };
        // Forward in bursts, back, forward again — every move instant.
        let path: Vec<usize> = (0..n).chain((3..n).rev()).chain(3..8).collect();
        for &i in &path {
            shown = i;
            request(shown, &mut seq);
            while let Ok(r) = rx.try_recv() {
                check(shown, seq, r);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        // Settle: the last photo must arrive, and be the right one.
        while let Ok(r) = rx.recv_timeout(Duration::from_millis(500)) {
            check(shown, seq, r);
        }
        assert!(accepted >= 1, "the photo finally shown never rendered");
    }

    /// Step 5's check: a crop drawn around a feature stays around it when
    /// the window is resized, when zoomed to 100 % and panned, and after the
    /// draft is saved and read back — because the draft holds fractions of
    /// the frame and the layout only decides where the frame is drawn.
    #[test]
    fn a_crop_around_a_feature_survives_resize_zoom_and_reopening() {
        let (ow, oh) = (4000.0, 3000.0);
        // The feature: a point at source pixel (3100, 700).
        let feature = (3100.0 / ow, 700.0 / oh);
        let mut e = Edits::default();
        e.geometry.crop = CropRect { left: 0.70, top: 0.15, right: 0.85, bottom: 0.32 };

        let layouts = [
            layout(ow, oh, 900.0, 600.0, 1.0, false, (0.0, 0.0)),
            layout(ow, oh, 1600.0, 1100.0, 2.0, false, (0.0, 0.0)),
            layout(ow, oh, 900.0, 600.0, 1.0, true, (3000.0, 800.0)),
            layout(ow, oh, 1300.0, 700.0, 1.5, true, (500.0, 2900.0)),
        ];
        // A drag of the right edge by 3 % of the frame, made by a pointer
        // moving that far on whatever frame is on screen.
        let mut results = Vec::new();
        for l in &layouts {
            let (fx, fy, fw, fh) = l.frame;
            let c = geometry::effective_crop(&e.geometry, ow, oh);
            let drawn = (fx + fw * c.left, fy + fh * c.top, fx + fw * c.right, fy + fh * c.bottom);
            let p = (fx + fw * feature.0, fy + fh * feature.1);
            assert!(drawn.0 < p.0 && p.0 < drawn.2 && drawn.1 < p.1 && p.1 < drawn.3, "{l:?}");

            let screen_dx = 0.03 * fw;
            let dragged = geometry::drag_crop(c, 4, screen_dx / fw, 0.0, e.geometry.aspect, ow, oh, 0);
            results.push(dragged);
        }
        for r in &results[1..] {
            assert!((r.right - results[0].right).abs() < 1e-12 && r.left == results[0].left);
        }
        assert!((results[0].right - 0.88).abs() < 1e-9);

        // Reopen: through the store Maple persists sessions with.
        let src = |i: i64| maple_export::SourceRef {
            image_id: i,
            hash: String::new(),
            path: format!("/p/{i}.jpg").into(),
            raw_path: None,
            filename: format!("{i}.jpg"),
            remote: false,
            origin_device: None,
            taken_at: None,
            width: Some(4000),
            height: Some(3000),
            orientation: 1,
        };
        let mut sess = maple_export::Session::new(
            "s", 1, "c", maple_export::ScopeKind::Collection, maple_export::Mode::Interactive,
            (0..3).map(src).collect(), Edits::default(), Default::default(),
        );
        sess.set_edits(2, e);
        let dir = tempfile::tempdir().unwrap();
        let store = maple_export::store::Store::new(dir.path());
        store.save_state(&maple_export::store::State { session: Some(sess), ..Default::default() }).unwrap();
        let back = store.load_state();
        assert_eq!(back.session.unwrap().draft(2).edits.geometry.crop, e.geometry.crop);
    }

    /// A preset ratio starts in the crop's orientation, Swap reaches the
    /// other one (the portrait 4:5 from a landscape photo), and a quarter
    /// turn carries the ratio round with the crop.
    #[test]
    fn a_ratio_chip_orients_swaps_and_turns_with_the_crop() {
        let dims = Some((4000.0, 3000.0));
        let shape = |e: &Edits| {
            let c = geometry::effective_crop(&e.geometry, 4000.0, 3000.0);
            let (fw, fh) = geometry::frame_dims(4000.0, 3000.0, e.geometry.quarter_turns);
            c.width() * fw / (c.height() * fh)
        };
        let mut e = Edits::default();
        choose_aspect(&mut e, aspect_for(3, (16.0, 9.0)), dims);
        assert!((shape(&e) - 1.25).abs() < 1e-6, "landscape crop: 4:5 starts as 5:4");
        assert_eq!(aspect_index(e.geometry.aspect), 3);
        let a = e.geometry.aspect.swapped();
        set_aspect(&mut e, a, dims);
        assert!((shape(&e) - 0.8).abs() < 1e-6, "swap gives the portrait 4:5");
        assert_eq!(aspect_index(e.geometry.aspect), 3);
        turn(&mut e, 1);
        assert!((shape(&e) - 1.25).abs() < 1e-6, "turned with the image");
        assert_eq!(geometry::constrain(e.geometry.crop, e.geometry.aspect, 4000.0, 3000.0, e.geometry.quarter_turns), e.geometry.crop);
    }
}
