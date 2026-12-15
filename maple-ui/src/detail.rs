//! Detail / lightbox window controller (Slint).
//!
//! Slint port of `views/library/detail_window/`. Opens a second top-level
//! [`DetailWindow`] showing one full-resolution image with pointer-anchored
//! zoom + pan, prev/next navigation through the records the grid was
//! displaying, a toggleable one-line EXIF strip, a collection-chips bar, and
//! a face detection overlay with click-to-assign and draw-new-box support.
//!
//! Like the old GTK detail window — and the existing `DEBUG_WIN` pattern —
//! the window is a singleton held in a `thread_local!` so re-activating a
//! grid cell reuses the same window instead of stacking new ones.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use slint::{ComponentHandle, Model, ModelRc, SharedString, Timer, TimerMode, VecModel};

use maple_db::{FaceDetection, LibraryImage};

use crate::face_overlay::{
    assign_to_name, assign_to_person, build_face_boxes, build_suggestions, delete_face,
    insert_new_face,
};
use crate::image_loader;
use crate::services::images as image_service;
use crate::transforms::{
    format_unix_ts, hit_test_face, normalise_draw_box, trimmed_name, truncate_value,
    EmbeddingMatrix, ViewportGeometry,
};
use crate::{CollectionChip, DetailWindow, ImageInfoRow};

thread_local! {
    /// The single live detail window (mirrors the old `DETAIL_CTX` singleton).
    static DETAIL: RefCell<Option<Detail>> = const { RefCell::new(None) };
}

/// Record list + face overlay state shared between [`navigate`] and
/// [`show_record`]. Cloning is cheap — every field is an `Rc`/`Arc`.
#[derive(Clone)]
struct NavState {
    records: Rc<RefCell<Vec<LibraryImage>>>,
    index: Rc<Cell<usize>>,
    db: Arc<Mutex<maple_db::Database>>,
    faces: Rc<RefCell<Vec<FaceDetection>>>,
    known_embeddings: Rc<RefCell<EmbeddingMatrix>>,
    current_image_id: Rc<Cell<i64>>,
    /// Whether the "ALL EXIF METADATA" section in the info panel is expanded.
    /// Reset to collapsed whenever a different image is shown.
    show_all_exif: Rc<Cell<bool>>,
    /// Poller for an in-flight rotation (see [`rotate_current`]). Held here
    /// so it outlives the callback that starts it; `Timer` stops itself on
    /// completion but the slot keeps it alive until then.
    rotate_timer: Rc<RefCell<Option<Timer>>>,
    /// The collection a photo was last added to through the picker — what
    /// `c` adds to. Lives here because the window (and so this state) is
    /// built once and only hidden on close, so it lasts the whole process.
    last_collection: Rc<Cell<Option<i64>>>,
}

/// The detail window and its shared state.
///
/// Not `Clone` — the generated `DetailWindow` handle isn't, and there should
/// only ever be one. The strong handle lives solely in the [`DETAIL`]
/// thread-local; callbacks capture a [`slint::Weak`] plus the shared `Rc`
/// fields, so no reference cycle forms through Slint.
struct Detail {
    window: DetailWindow,
    nav: NavState,
}

/// Open (or reuse) the detail window for `records[index]`, syncing dark-mode state.
pub fn open(
    records: Vec<LibraryImage>,
    index: usize,
    db: Arc<Mutex<maple_db::Database>>,
    is_dark: bool,
) {
    if DETAIL.with(|d| d.borrow().is_none()) {
        match build(db) {
            Ok(d) => DETAIL.with(|cell| *cell.borrow_mut() = Some(d)),
            Err(e) => {
                tracing::error!("Failed to build detail window: {e}");
                return;
            }
        }
    }

    DETAIL.with(|cell| {
        let guard = cell.borrow();
        let Some(detail) = guard.as_ref() else { return };
        detail.window.set_dark(is_dark);
        let len = records.len();
        *detail.nav.records.borrow_mut() = records;
        detail.nav.index.set(index.min(len.saturating_sub(1)));

        show_current(detail);

        if let Err(e) = detail.window.show() {
            tracing::error!("Failed to show detail window: {e}");
        }
    });
}

/// Propagate a theme change to the detail window while it is open.
pub fn set_dark(dark: bool) {
    DETAIL.with(|d| {
        let guard = d.borrow();
        if let Some(detail) = guard.as_ref() {
            detail.window.set_dark(dark);
        }
    });
}

/// Build a fresh detail window and wire its callbacks (once).
fn build(db: Arc<Mutex<maple_db::Database>>) -> Result<Detail, slint::PlatformError> {
    let window = DetailWindow::new()?;
    let nav = NavState {
        records: Rc::new(RefCell::new(Vec::new())),
        index: Rc::new(Cell::new(0usize)),
        db,
        faces: Rc::new(RefCell::new(Vec::new())),
        known_embeddings: Rc::new(RefCell::new(EmbeddingMatrix::empty())),
        current_image_id: Rc::new(Cell::new(0)),
        show_all_exif: Rc::new(Cell::new(false)),
        rotate_timer: Rc::new(RefCell::new(None)),
        last_collection: Rc::new(Cell::new(None)),
    };

    wire_navigation(&window, &nav);
    wire_collections(&window, &nav);
    wire_info_panel(&window, &nav);
    wire_face_overlay(&window, &nav);

    Ok(Detail { window, nav })
}

// ── Navigation ────────────────────────────────────────────────────

/// Wire prev/next, close, fullscreen, open-externally and rotate.
fn wire_navigation(window: &DetailWindow, nav: &NavState) {
    window.on_prev({
        let w = window.as_weak();
        let nav = nav.clone();
        move || navigate(&w, &nav, -1)
    });
    window.on_next({
        let w = window.as_weak();
        let nav = nav.clone();
        move || navigate(&w, &nav, 1)
    });

    window.on_close_requested({
        let w = window.as_weak();
        move || {
            if let Some(w) = w.upgrade() {
                let _ = w.hide();
            }
        }
    });

    window.on_toggle_fullscreen({
        let w = window.as_weak();
        move || {
            if let Some(w) = w.upgrade() {
                let fs = !w.window().is_fullscreen();
                w.window().set_fullscreen(fs);
                w.set_is_fullscreen(fs);
            }
        }
    });

    window.on_open_external({
        let nav = nav.clone();
        move || {
            let recs = nav.records.borrow();
            if let Some(rec) = recs.get(nav.index.get()) {
                if let Err(e) = open::that_detached(&rec.path) {
                    tracing::warn!("Failed to open {} externally: {e}", rec.path.display());
                }
            }
        }
    });

    window.on_rotate({
        let w = window.as_weak();
        let nav = nav.clone();
        move |clockwise| rotate_current(&w, &nav, clockwise)
    });
}

// ── Collection chips ──────────────────────────────────────────────

fn wire_collections(window: &DetailWindow, nav: &NavState) {
    window.on_remove_collection({
        let w = window.as_weak();
        let nav = nav.clone();
        move |coll_id| {
            let image_id = match nav.records.borrow().get(nav.index.get()) {
                Some(rec) => rec.id,
                None => return,
            };
            crate::services::collections::remove_image_from_collection(&nav.db, coll_id as i64, image_id);
            if let Some(w) = w.upgrade() {
                refresh_chips(&w, &nav, image_id);
            }
        }
    });

    // Load all collections and open the inline picker panel.
    window.on_add_to_collection({
        let w = window.as_weak();
        let nav = nav.clone();
        move || {
            if let Some(w) = w.upgrade() {
                open_collection_picker(&w, &nav);
            }
        }
    });

    window.on_add_to_collection_confirm({
        let w = window.as_weak();
        let nav = nav.clone();
        move |coll_id| {
            let Some(image_id) = current_image_id(&nav) else { return };
            if !crate::services::collections::add_image_to_collection(&nav.db, coll_id as i64, image_id) {
                return;
            }
            nav.last_collection.set(Some(coll_id as i64));
            if let Some(w) = w.upgrade() {
                let name = w
                    .get_available_collections()
                    .iter()
                    .find(|c| c.id == coll_id)
                    .map(|c| c.name)
                    .unwrap_or_default();
                w.set_last_collection_name(name);
                refresh_chips(&w, &nav, image_id);
            }
        }
    });

    // `c`: add to the remembered collection. With none remembered yet — or
    // one that has since been deleted — open the picker instead, so the
    // first press is how a collection gets chosen.
    window.on_add_to_last_collection({
        let w = window.as_weak();
        let nav = nav.clone();
        move || {
            use crate::services::collections::{add_image_to_known_collection, QuickAdd};
            let Some(w) = w.upgrade() else { return };
            let Some(image_id) = current_image_id(&nav) else { return };
            let Some(coll_id) = nav.last_collection.get() else {
                open_collection_picker(&w, &nav);
                return;
            };
            match add_image_to_known_collection(&nav.db, coll_id, image_id) {
                QuickAdd::Added(name) => {
                    w.set_last_collection_name(name.into());
                    refresh_chips(&w, &nav, image_id);
                }
                QuickAdd::AlreadyMember(name) => w.set_last_collection_name(name.into()),
                QuickAdd::Gone => {
                    nav.last_collection.set(None);
                    w.set_last_collection_name("".into());
                    open_collection_picker(&w, &nav);
                }
            }
        }
    });
}

fn current_image_id(nav: &NavState) -> Option<i64> {
    nav.records.borrow().get(nav.index.get()).map(|rec| rec.id)
}

fn open_collection_picker(w: &DetailWindow, nav: &NavState) {
    match crate::services::collections::load_all_collections(&nav.db) {
        Ok(chips) => {
            w.set_available_collections(chips_model(chips));
            w.set_picker_read_failed(false);
        }
        Err(err) => {
            tracing::warn!("Failed to load collection picker: {err:#}");
            w.set_picker_read_failed(true);
        }
    }
    w.set_add_coll_panel_open(true);
}

// ── Info panel ────────────────────────────────────────────────────

fn wire_info_panel(window: &DetailWindow, nav: &NavState) {
    window.on_retry_image_info({
        let w = window.as_weak();
        let nav = nav.clone();
        move || {
            if let Some(window) = w.upgrade() {
                refresh_info_rows(&window, &nav);
            }
        }
    });
    window.on_retry_details({
        let w = window.as_weak();
        let nav = nav.clone();
        move || {
            if let (Some(window), Some(id)) = (w.upgrade(), current_image_id(&nav)) {
                refresh_details(&window, &nav, id);
                refresh_info_rows(&window, &nav);
            }
        }
    });
    window.on_toggle_all_exif({
        let w = window.as_weak();
        let nav = nav.clone();
        move || {
            nav.show_all_exif.set(!nav.show_all_exif.get());
            if let Some(window) = w.upgrade() {
                refresh_info_rows(&window, &nav);
            }
        }
    });
}

// ── Face overlay ──────────────────────────────────────────────────

fn wire_face_overlay(window: &DetailWindow, nav: &NavState) {
    window.on_toggle_faces({
        let w = window.as_weak();
        move || {
            if let Some(w) = w.upgrade() {
                let now = !w.get_show_faces();
                w.set_show_faces(now);
            }
        }
    });

    window.on_toggle_face_draw({
        let w = window.as_weak();
        move || {
            if let Some(w) = w.upgrade() {
                let now = !w.get_face_draw_mode();
                w.set_face_draw_mode(now);
                if !now {
                    // Exiting draw mode clears any in-progress drag visuals.
                    w.set_draw_dragging(false);
                }
            }
        }
    });

    // Click hit-testing done in Rust using the geo-* properties exposed from
    // the Slint viewport geometry (zoom-area delegates all clicks here).
    window.on_face_area_clicked({
        let w = window.as_weak();
        let nav = nav.clone();
        move |vp_x, vp_y| {
            let Some(w) = w.upgrade() else { return };
            if !w.get_show_faces() || w.get_face_draw_mode() {
                return;
            }
            let Some(fid) = hit_test_face(&nav.faces.borrow(), geometry(&w), vp_x, vp_y) else {
                return;
            };
            let embedding = {
                let f = nav.faces.borrow();
                f.iter()
                    .find(|f| f.id == fid)
                    .map(|f| f.embedding.clone())
                    .unwrap_or_default()
            };
            let sugs = build_suggestions(&embedding, &nav.known_embeddings.borrow());
            w.set_face_suggestions(sugs);
            w.set_face_panel_id(fid as i32);
            w.set_face_name_entry(SharedString::new());
            w.set_face_panel_open(true);
        }
    });

    window.on_face_assign_person({
        let w = window.as_weak();
        let nav = nav.clone();
        move |face_id, person_id| {
            let Some(w) = w.upgrade() else { return };
            if assign_to_person(face_id as i64, person_id as i64, &mut nav.faces.borrow_mut(), &nav.db) {
                let boxes = build_face_boxes(&nav.faces.borrow(), &nav.known_embeddings.borrow());
                w.set_face_boxes(boxes);
                w.set_face_panel_open(false);
            }
        }
    });

    window.on_face_assign_name({
        let w = window.as_weak();
        let nav = nav.clone();
        move |face_id, name| {
            let Some(name) = trimmed_name(&name) else { return };
            let Some(w) = w.upgrade() else { return };
            if assign_to_name(
                face_id as i64,
                &name,
                &mut nav.faces.borrow_mut(),
                &mut nav.known_embeddings.borrow_mut(),
                &nav.db,
            )
            .is_some()
            {
                let boxes = build_face_boxes(&nav.faces.borrow(), &nav.known_embeddings.borrow());
                w.set_face_boxes(boxes);
                w.set_face_panel_open(false);
                w.set_face_name_entry(SharedString::new());
            }
        }
    });

    window.on_face_delete({
        let w = window.as_weak();
        let nav = nav.clone();
        move |face_id| {
            let Some(w) = w.upgrade() else { return };
            delete_face(face_id as i64, &mut nav.faces.borrow_mut(), &nav.db);
            let boxes = build_face_boxes(&nav.faces.borrow(), &nav.known_embeddings.borrow());
            w.set_face_boxes(boxes);
            w.set_face_panel_open(false);
        }
    });

    // face-draw-done passes raw viewport coords; normalise here using the
    // geo-* properties (img-left, disp-w, etc.) exposed from the Slint model.
    window.on_face_draw_done({
        let w = window.as_weak();
        let nav = nav.clone();
        move |vx0, vy0, vx1, vy1| {
            let Some(w) = w.upgrade() else { return };
            let iid = nav.current_image_id.get();
            if iid == 0 {
                return;
            }
            let Some(bbox) = normalise_draw_box(geometry(&w), vx0, vy0, vx1, vy1) else {
                return;
            };
            // Bind the insert's result to a `let` first: an `if let`
            // scrutinee's temporaries live to the end of the success block
            // (edition 2024's rescoping only shortens them before `else`), so
            // the `borrow_mut()` guard would still be held when the body
            // re-borrows `nav.faces` below — a BorrowError panic, and inside a
            // Slint callback that is a non-unwinding abort.
            let inserted = insert_new_face(iid, bbox, &mut nav.faces.borrow_mut(), &nav.db);
            if let Some(face_id) = inserted {
                let boxes = build_face_boxes(&nav.faces.borrow(), &nav.known_embeddings.borrow());
                w.set_face_boxes(boxes);
                // Immediately open the assignment panel for the new box.
                let sugs = build_suggestions(&[], &nav.known_embeddings.borrow());
                w.set_face_suggestions(sugs);
                w.set_face_panel_id(face_id as i32);
                w.set_face_name_entry(SharedString::new());
                w.set_face_panel_open(true);
            }
        }
    });

    window.on_face_panel_close({
        let w = window.as_weak();
        move || {
            if let Some(w) = w.upgrade() {
                w.set_face_panel_open(false);
                w.set_face_name_entry(SharedString::new());
            }
        }
    });
}

/// Snapshot the window's current image placement for face hit-testing.
fn geometry(w: &DetailWindow) -> ViewportGeometry {
    ViewportGeometry {
        img_left: w.get_geo_img_left(),
        img_top: w.get_geo_img_top(),
        disp_w: w.get_geo_disp_w(),
        disp_h: w.get_geo_disp_h(),
    }
}

/// Move `delta` steps through the record list (+1 next, -1 prev).
fn navigate(w: &slint::Weak<DetailWindow>, nav: &NavState, delta: i32) {
    let Some(window) = w.upgrade() else { return };
    if window.get_loading() {
        return;
    }
    let len = nav.records.borrow().len();
    if len == 0 {
        return;
    }
    let cur = nav.index.get();
    let new = (cur as i64 + delta as i64).clamp(0, len as i64 - 1) as usize;
    if new == cur {
        return;
    }
    nav.index.set(new);
    show_record(&window, nav);
}

/// Rotate the current record's EXIF orientation 90° CW/CCW.
///
/// The rewrite happens in-place on disk (background thread — it's a full
/// read + write of the file), so the button pair is disabled via `rotating`
/// until it completes. `NavState` holds `Rc`/`RefCell` fields, so it can't
/// cross into a `Send` closure (unlike `image_loader`'s `upgrade_in_event_loop`
/// use) — instead a `slint::Timer` polls an mpsc channel on the UI thread,
/// the same pattern `grid.rs` uses for its thumbnail loader.
///
/// On success the DB record and in-memory `nav.records` entry are updated
/// and the image is reloaded (dimensions can swap between portrait/
/// landscape); on failure (RAW file, no EXIF Orientation tag, …) the message
/// surfaces via the existing `error-text` overlay.
fn rotate_current(w: &slint::Weak<DetailWindow>, nav: &NavState, clockwise: bool) {
    let Some(window) = w.upgrade() else { return };
    if window.get_rotating() || window.get_loading() {
        return;
    }
    let (image_id, path) = {
        let recs = nav.records.borrow();
        match recs.get(nav.index.get()) {
            Some(r) => (r.id, r.path.clone()),
            None => return,
        }
    };

    window.set_rotating(true);
    window.set_error_text(SharedString::new());

    let (tx, rx) = mpsc::channel::<Result<(u16, [u8; 32]), String>>();
    std::thread::spawn(move || {
        let _ = tx.send(maple_db::rotate_image_file(&path, clockwise).map_err(|e| e.to_string()));
    });

    let rotate_timer_slot = nav.rotate_timer.clone();
    let w = w.clone();
    let nav = nav.clone();
    let slot = rotate_timer_slot.clone();
    let timer = Timer::default();
    timer.start(TimerMode::Repeated, Duration::from_millis(32), move || {
        let outcome = match rx.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => Err("Rotation worker vanished".to_owned()),
        };
        if let Some(t) = slot.borrow().as_ref() {
            t.stop();
        }
        let Some(window) = w.upgrade() else { return };
        match outcome {
            Ok((new_orientation, new_hash)) => {
                if let Err(e) = maple_db::lock_db(&nav.db).update_image_hash_and_orientation(
                    image_id,
                    &new_hash,
                    new_orientation as i64,
                ) {
                    tracing::warn!("Failed to update DB after rotation: {e}");
                }
                if let Some(rec) = nav.records.borrow_mut().get_mut(nav.index.get()) {
                    rec.meta.orientation = Some(new_orientation as i64);
                    rec.hash = Some(new_hash);
                }
                window.set_rotating(false);
                show_record(&window, &nav);
                // The library grid's cached thumbnail is keyed by the old
                // hash — reload so the grid picks up the rotated image.
                crate::grid::request_reload();
            }
            Err(msg) => {
                window.set_error_text(format!("Rotation failed: {msg}").into());
                window.set_rotating(false);
            }
        }
    });
    *rotate_timer_slot.borrow_mut() = Some(timer);
}

fn show_current(detail: &Detail) {
    show_record(&detail.window, &detail.nav);
}

/// Build the flat list of key-value rows for the info popup.
///
/// `show_all_exif` controls whether the comprehensive "ALL EXIF METADATA"
/// section (every captured tag beyond the curated rows above) is expanded.
fn build_info_rows(
    rec: &LibraryImage,
    info: image_service::ImageInfoData,
    face_count: usize,
    show_all_exif: bool,
) -> ModelRc<ImageInfoRow> {
    let mut rows: Vec<ImageInfoRow> = Vec::new();

    let section = |label: &str| ImageInfoRow {
        label: label.into(),
        value: SharedString::new(),
        is_section: true,
        is_toggle: false,
    };
    let row = |label: &str, value: String| ImageInfoRow {
        label: label.into(),
        value: truncate_value(&value).into(),
        is_section: false,
        is_toggle: false,
    };

    // ── File ────────────────────────────────────────────────────────
    rows.push(section("FILE"));
    if let Some(ref name) = rec.meta.filename {
        rows.push(row("Filename", name.clone()));
    }
    rows.push(row("Path", rec.path.to_string_lossy().into_owned()));
    if let Some(ref raw) = rec.raw_path {
        rows.push(row("RAW companion", raw.to_string_lossy().into_owned()));
    }
    rows.push(row(
        "Status",
        match rec.status {
            maple_db::ImageStatus::Present => "Present".into(),
            maple_db::ImageStatus::Missing => "Missing".into(),
        },
    ));
    rows.push(row("Added", format_unix_ts(rec.added_at)));
    if let Some(hash) = rec.hash {
        let hex: String = hash.iter().map(|b| format!("{b:02x}")).collect::<String>()[..16].to_owned();
        rows.push(row("Hash (BLAKE3)", format!("{hex}…")));
    }
    if let Some(stack_id) = rec.stack_id {
        let size = rec.stack_size.unwrap_or(0);
        rows.push(row("Stack", format!("#{stack_id}  ({size} images)")));
    }

    // ── Camera ──────────────────────────────────────────────────────
    rows.push(section("CAMERA"));
    match (&rec.meta.make, &rec.meta.model) {
        (Some(make), Some(model)) => rows.push(row("Camera", format!("{make} {model}"))),
        (Some(make), None) => rows.push(row("Camera", make.clone())),
        (None, Some(model)) => rows.push(row("Camera", model.clone())),
        _ => {}
    }
    if let Some(ref lens) = rec.meta.lens {
        rows.push(row("Lens", lens.clone()));
    }
    if let Some(fl) = rec.meta.focal_length {
        rows.push(row("Focal length", format!("{fl:.0} mm")));
    }
    if let Some(ap) = rec.meta.aperture {
        rows.push(row("Aperture", format!("f/{ap:.1}")));
    }
    if let Some(iso) = rec.meta.iso {
        rows.push(row("ISO", format!("{iso}")));
    }

    // ── Image ───────────────────────────────────────────────────────
    rows.push(section("IMAGE"));
    if let (Some(w), Some(h)) = (rec.meta.width, rec.meta.height) {
        rows.push(row("Dimensions", format!("{w} × {h} px")));
    }
    if let Some(ts) = rec.meta.taken_at {
        rows.push(row("Taken", format_unix_ts(ts)));
    }
    if let Some(ori) = rec.meta.orientation {
        let label = match ori {
            1 => "1 (Normal)".into(),
            3 => "3 (180°)".into(),
            6 => "6 (90° CW)".into(),
            8 => "8 (90° CCW)".into(),
            n => format!("{n}"),
        };
        rows.push(row("Orientation", label));
    }

    // ── AI descriptions ─────────────────────────────────────────────
    if !info.ai_descriptions.is_empty() {
        rows.push(section("AI DESCRIPTION"));
        for (model_id, desc) in info.ai_descriptions {
            rows.push(row(&model_id, desc));
        }
    }

    // ── Faces ───────────────────────────────────────────────────────
    if face_count > 0 {
        rows.push(section("FACES"));
        rows.push(row(
            "Detected",
            format!("{face_count} face{}", if face_count == 1 { "" } else { "s" }),
        ));
    }

    // ── All EXIF (comprehensive, collapsible) ─────────────────────────
    let exif_tags = info.exif_tags;
    if !exif_tags.is_empty() {
        rows.push(ImageInfoRow {
            label: format!(
                "ALL EXIF METADATA ({}) — {}",
                exif_tags.len(),
                if show_all_exif { "HIDE" } else { "SHOW" }
            )
            .into(),
            value: SharedString::new(),
            is_section: true,
            is_toggle: true,
        });
        if show_all_exif {
            for (tag, value) in &exif_tags {
                rows.push(row(tag, value.clone()));
            }
        }
    }

    ModelRc::from(Rc::new(VecModel::from(rows)))
}

/// Update window chrome for the current record and kick off the async decode.
fn show_record(window: &DetailWindow, nav: &NavState) {
    let rec = match nav.records.borrow().get(nav.index.get()) {
        Some(r) => r.clone(),
        None => return,
    };

    let filename = rec.meta.filename.clone().unwrap_or_else(|| "Image".to_owned());
    window.set_filename(filename.into());
    window.set_error_text(SharedString::new());
    window.set_loading(true);
    window.set_face_panel_open(false);
    window.invoke_reset_view();

    // A failed refresh may keep this photo's data, never another photo's.
    if nav.current_image_id.replace(rec.id) != rec.id {
        nav.faces.borrow_mut().clear();
        *nav.known_embeddings.borrow_mut() = EmbeddingMatrix::empty();
        window.set_collection_chips(ModelRc::default());
        window.set_face_boxes(ModelRc::default());
        window.set_image_info_rows(ModelRc::default());
        nav.show_all_exif.set(false);
    }
    refresh_details(window, nav, rec.id);
    refresh_info_rows(window, nav);

    image_loader::load_full_image(full_image_source(&rec), window.as_weak());
}

/// Where this record's full-resolution pixels come from.
///
/// A remote row's `path` is the *master's* path and must never be opened —
/// the file behind it does not exist on this machine. Falling back to disk
/// when the hash is missing is deliberate: that combination should not happen
/// (every row carries a content hash), and a failed open with a real path in
/// the message is easier to diagnose than a silent blank.
fn full_image_source(rec: &LibraryImage) -> image_loader::Source {
    if rec.lost {
        let held_on = crate::remote::blobs().peer_name(rec.origin_device.as_deref());
        return image_loader::Source::Lost { held_on };
    }
    match (rec.locality.is_remote(), rec.hash) {
        (true, Some(hash)) => {
            let blobs = crate::remote::blobs();
            // Resolved here, on the UI thread, because this is where
            // `origin_device` is in hand; the loader threads carry only the
            // handle. Same rule the grid tile uses, so the two views never
            // disagree about whether a photo is fetchable.
            let held_on = blobs.peer_name(rec.origin_device.as_deref());
            image_loader::Source::Master {
                blobs,
                hash,
                origin_path: rec.path.clone(),
                held_on,
            }
        }
        _ => image_loader::Source::Disk(rec.path.clone()),
    }
}

/// Rebuild just the info-panel rows for the currently shown record, e.g.
/// after toggling the "all EXIF" section — no image reload needed.
fn refresh_info_rows(window: &DetailWindow, nav: &NavState) {
    let Some(rec) = nav.records.borrow().get(nav.index.get()).cloned() else {
        return;
    };
    match image_service::load_image_info_data(&nav.db, rec.id) {
        Ok(info) => {
            let face_count = nav.faces.borrow().len();
            window.set_image_info_rows(build_info_rows(&rec, info, face_count, nav.show_all_exif.get()));
            window.set_info_read_failed(false);
        }
        Err(err) => {
            tracing::warn!("Failed to read metadata for image {}: {err:#}", rec.id);
            // The file and camera fields are already part of the grid row.
            // Keep them available even if the optional metadata read failed.
            if window.get_image_info_rows().row_count() == 0 {
                window.set_image_info_rows(build_info_rows(
                    &rec, image_service::ImageInfoData::default(), nav.faces.borrow().len(), false,
                ));
            }
            window.set_info_read_failed(true);
        }
    }
}

fn refresh_details(window: &DetailWindow, nav: &NavState, image_id: i64) {
    match image_service::load_image_detail(&nav.db, image_id) {
        Ok(detail) => {
            window.set_collection_chips(chips_model(detail.collection_chips));
            window.set_face_boxes(build_face_boxes(&detail.faces, &detail.embeddings));
            *nav.faces.borrow_mut() = detail.faces;
            *nav.known_embeddings.borrow_mut() = detail.embeddings;
            window.set_details_read_failed(false);
        }
        Err(err) => {
            tracing::warn!("Failed to read faces and collections for image {image_id}: {err:#}");
            window.set_details_read_failed(true);
        }
    }
}

fn refresh_chips(window: &DetailWindow, nav: &NavState, image_id: i64) {
    match image_service::load_collection_chips(&nav.db, image_id) {
        Ok(chips) => window.set_collection_chips(chips_model(chips)),
        Err(err) => {
            tracing::warn!("Failed to refresh collections for image {image_id}: {err:#}");
            window.set_details_read_failed(true);
        }
    }
}

fn chips_model(chips: Vec<CollectionChip>) -> ModelRc<CollectionChip> {
    ModelRc::from(Rc::new(VecModel::from(chips)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use maple_db::{ImageStatus, Locality};

    fn record(locality: Locality, hash: Option<[u8; 32]>) -> LibraryImage {
        LibraryImage {
            id: 1,
            path: "/workstation/photos/a.jpg".into(),
            raw_path: None,
            added_at: 0,
            status: ImageStatus::Present,
            meta: maple_db::ImageMetadata::default(),
            hash,
            stack_id: None,
            stack_size: None,
            search_hit: None,
            locality,
            origin_device: None,
            lost: false,
        }
    }

    #[test]
    fn file_details_remain_available_without_supplemental_metadata() {
        let rec = record(Locality::Local, None);
        let rows = build_info_rows(&rec, image_service::ImageInfoData::default(), 0, false);
        assert!(rows.iter().any(|r| r.label == "Path" && r.value.ends_with("a.jpg")));
        assert!(!rows.iter().any(|r| r.is_toggle));
        let info = image_service::ImageInfoData {
            ai_descriptions: vec![("model".into(), "portrait".into())],
            exif_tags: vec![("Lens".into(), "50 mm".into())],
        };
        let rows = build_info_rows(&rec, info, 0, true);
        assert!(rows.iter().any(|r| r.label == "model" && r.value == "portrait"));
        assert!(rows.iter().any(|r| r.label == "Lens" && r.value == "50 mm"));
    }

    #[test]
    fn a_remote_record_is_loaded_from_the_master_not_from_its_path() {
        // The path in a remote row belongs to the *other* machine. Opening it
        // would either fail or, worse, show whatever happens to sit there.
        let source = full_image_source(&record(Locality::Remote, Some([7; 32])));
        assert!(matches!(source, image_loader::Source::Master { .. }));
    }

    #[test]
    fn a_local_record_still_comes_off_the_disk() {
        let source = full_image_source(&record(Locality::Local, Some([7; 32])));
        assert!(matches!(source, image_loader::Source::Disk(_)));
    }

    #[test]
    fn a_remote_record_with_no_hash_has_nothing_to_fetch_with() {
        // The hash *is* the blob key, so there is no remote request to make.
        // Falling back to the path fails with a real filename in the message,
        // which is easier to diagnose than a silent blank pane.
        let source = full_image_source(&record(Locality::Remote, None));
        assert!(matches!(source, image_loader::Source::Disk(_)));
    }
}
