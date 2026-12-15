//! Dedicated face-tagging window controller.
//!
//! Iterates through every real, untagged, non-skipped face across all present
//! images, showing each one as a square crop centred on the detection bounding
//! box with one full bbox-diameter of padding in every direction.  Pixels
//! outside the image bounds are filled with mid-grey so every face appears at a
//! consistent visual size regardless of proximity to the image edge.  The
//! detection box is drawn over the crop with the best match's name above it.
//!
//! An action (Approve / Assign / Delete / Skip) advances to the next face still
//! pending, but nothing leaves the list: a session is the queue as it was when
//! the window opened, and ←/→ walk all of it, so a face handled a moment ago
//! can be gone back to and answered differently.
//!
//! **Delete is deferred to the end of the session.**  Backspace marks the face
//! skipped in the database at once — so it is out of the queue for good even if
//! the app dies — and only deletes the detection when the session ends (Back,
//! closing the window, or reopening it).  That is what lets going back to a
//! deleted face still offer it: Backspace again restores it, and assigning it
//! a person simply wins, since assignment clears the skipped flag.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use slint::{ComponentHandle, Image, Rgb8Pixel, SharedPixelBuffer, SharedString};

use crate::face_crop::extract_crop_with_box;
use crate::face_overlay::build_suggestions;
use crate::services::faces as face_service;
use crate::services::people::{collect_untagged_faces, UntaggedFace as FaceEntry};
use crate::transforms::EmbeddingMatrix;
use crate::FaceTagWindow;

thread_local! {
    static FACE_TAG: RefCell<Option<FaceTagCtx>> = const { RefCell::new(None) };
}

/// Side length of the crop delivered to Slint (pixels, RGB8).
const CROP_PX: u32 = 480;

type Db = Arc<Mutex<maple_db::Database>>;

/// What has happened to a face during this session.
#[derive(Clone, Debug, PartialEq)]
enum Status {
    Pending,
    Assigned(String),
    Skipped,
    /// Marked skipped in the DB; the detection is deleted when the session ends.
    Deleted,
}

impl Status {
    fn label(&self) -> String {
        match self {
            Status::Pending => String::new(),
            Status::Assigned(name) => format!("Assigned to {name}"),
            Status::Skipped => "Skipped".to_owned(),
            Status::Deleted => "Deleted — ⌫ restores".to_owned(),
        }
    }
}

struct Session {
    entries: Vec<FaceEntry>,
    status: Vec<Status>,
    index: usize,
    known: EmbeddingMatrix,
    /// `[face] similarity_threshold`, read once per session.
    threshold: f32,
}

impl Session {
    fn empty() -> Self {
        Session {
            entries: Vec::new(),
            status: Vec::new(),
            index: 0,
            known: EmbeddingMatrix::empty(),
            threshold: 0.0,
        }
    }

    fn position(&self, face_id: i64) -> Option<usize> {
        self.entries.iter().position(|e| e.face.id == face_id)
    }

    /// Best match for entry `i`, if the embeddings give a real score.
    fn top_match(&self, i: usize) -> Option<(i64, String, f32)> {
        let e = self.entries.get(i)?;
        self.known
            .top_k(&e.face.embedding, 1)
            .into_iter()
            .next()
            .filter(|(_, _, sim)| sim.is_finite())
    }
}

/// The next pending entry after `from`, wrapping round to the start.
fn next_pending(status: &[Status], from: usize) -> Option<usize> {
    (from + 1..status.len())
        .chain(0..from.min(status.len()))
        .find(|&i| status[i] == Status::Pending)
}

struct FaceTagCtx {
    window: FaceTagWindow,
    session: Rc<RefCell<Session>>,
    db: Db,
}

/// Open the face-tagging window over all currently untagged faces.
pub fn open(db: Db) {
    if FACE_TAG.with(|c| c.borrow().is_none()) {
        match build(db.clone()) {
            Ok(ctx) => FACE_TAG.with(|c| *c.borrow_mut() = Some(ctx)),
            Err(e) => {
                tracing::error!("face_tag: build: {e}");
                return;
            }
        }
    }

    FACE_TAG.with(|cell| {
        let guard = cell.borrow();
        let Some(ctx) = guard.as_ref() else { return };
        // A failed refresh must not finalize deferred deletions or discard
        // the current position. Only replace the session after all reads succeed.
        let next = match read_session(&db) {
            Ok(session) => session,
            Err(err) => {
                tracing::warn!("Failed to load face queue: {err:#}");
                ctx.window.set_read_failed(true);
                ctx.window.invoke_focus_keys();
                ctx.window.show().unwrap_or_else(|e| tracing::error!("face_tag: show: {e}"));
                return;
            }
        };
        ctx.window.set_read_failed(false);
        end_session(&ctx.session, &ctx.db);
        if next.entries.is_empty() {
            tracing::info!("face_tag: no untagged faces");
            let _ = ctx.window.hide();
            return;
        }
        *ctx.session.borrow_mut() = next;
        load_face(&ctx.window.as_weak(), &ctx.session);
        ctx.window.show().unwrap_or_else(|e| tracing::error!("face_tag: show: {e}"));
    });
}

fn read_session(db: &Db) -> anyhow::Result<Session> {
    let entries = collect_untagged_faces(db)?;
    if entries.is_empty() {
        return Ok(Session::empty());
    }
    Ok(Session {
        status: vec![Status::Pending; entries.len()],
        entries,
        index: 0,
        known: face_service::load_embedding_matrix(db)?,
        threshold: maple_state::Settings::load().face.similarity_threshold,
    })
}

// ── Window construction ────────────────────────────────────────────

fn build(db: Db) -> Result<FaceTagCtx, slint::PlatformError> {
    let window = FaceTagWindow::new()?;
    let session = Rc::new(RefCell::new(Session::empty()));

    window.on_retry({
        let db = db.clone();
        move || open(db.clone())
    });

    window.on_back({
        let w = window.as_weak();
        let session = session.clone();
        let db = db.clone();
        move || {
            end_session(&session, &db);
            if let Some(w) = w.upgrade() {
                w.hide().ok();
            }
        }
    });

    window.window().on_close_requested({
        let session = session.clone();
        let db = db.clone();
        move || {
            end_session(&session, &db);
            slint::CloseRequestResponse::HideWindow
        }
    });

    window.on_prev_face({
        let w = window.as_weak();
        let session = session.clone();
        move || {
            {
                let mut s = session.borrow_mut();
                if s.index == 0 {
                    return;
                }
                s.index -= 1;
            }
            load_face(&w, &session);
        }
    });

    window.on_next_face({
        let w = window.as_weak();
        let session = session.clone();
        move || {
            {
                let mut s = session.borrow_mut();
                if s.index + 1 >= s.entries.len() {
                    return;
                }
                s.index += 1;
            }
            load_face(&w, &session);
        }
    });

    window.on_approve_face({
        let w = window.as_weak();
        let session = session.clone();
        let db = db.clone();
        move || {
            let pick = {
                let s = session.borrow();
                s.entries
                    .get(s.index)
                    .map(|e| e.face.id)
                    .zip(s.top_match(s.index).map(|(pid, _, _)| pid))
            };
            if let Some((face_id, person_id)) = pick {
                assign_person(&w, &session, &db, face_id, person_id);
            }
        }
    });

    window.on_face_assign_person({
        let w = window.as_weak();
        let session = session.clone();
        let db = db.clone();
        move |face_id, person_id| {
            assign_person(&w, &session, &db, face_id as i64, person_id as i64);
        }
    });

    window.on_face_assign_name({
        let w = window.as_weak();
        let session = session.clone();
        let db = db.clone();
        move |face_id, name| {
            let name = name.trim().to_owned();
            if name.is_empty() {
                return;
            }
            let face_id = face_id as i64;
            let Some(person_id) = face_service::assign_face_to_name(&db, face_id, &name) else {
                return;
            };
            record_assignment(&session, face_id, person_id, name);
            advance(&w, &session);
        }
    });

    window.on_face_delete({
        let w = window.as_weak();
        let session = session.clone();
        let db = db.clone();
        move |face_id| {
            let face_id = face_id as i64;
            let restore = {
                let mut s = session.borrow_mut();
                let Some(i) = s.position(face_id) else { return };
                let restore = s.status[i] == Status::Deleted;
                s.status[i] = if restore { Status::Pending } else { Status::Deleted };
                restore
            };
            if restore {
                face_service::unskip_face(&db, face_id);
                load_face(&w, &session);
            } else {
                face_service::skip_face(&db, face_id);
                advance(&w, &session);
            }
        }
    });

    window.on_face_skip({
        let w = window.as_weak();
        let session = session.clone();
        let db = db.clone();
        move |face_id| {
            let face_id = face_id as i64;
            face_service::skip_face(&db, face_id);
            {
                let mut s = session.borrow_mut();
                let Some(i) = s.position(face_id) else { return };
                s.status[i] = Status::Skipped;
            }
            advance(&w, &session);
        }
    });

    Ok(FaceTagCtx { window, session, db })
}

// ── Actions ────────────────────────────────────────────────────────

fn assign_person(
    w: &slint::Weak<FaceTagWindow>,
    session: &Rc<RefCell<Session>>,
    db: &Db,
    face_id: i64,
    person_id: i64,
) {
    if !face_service::assign_face_to_person(db, face_id, person_id) {
        return;
    }
    let name = session.borrow().known.person_name(person_id).unwrap_or("?").to_owned();
    record_assignment(session, face_id, person_id, name);
    advance(w, session);
}

/// Mark the face assigned and teach the matcher its embedding, so the faces
/// still to come are suggested against everything tagged so far.
fn record_assignment(session: &Rc<RefCell<Session>>, face_id: i64, person_id: i64, name: String) {
    let mut s = session.borrow_mut();
    let Some(i) = s.position(face_id) else { return };
    let embedding = s.entries[i].face.embedding.clone();
    s.known.add(person_id, name.clone(), &embedding);
    s.status[i] = Status::Assigned(name);
}

/// Apply the session's deferred deletes and empty it.  Idempotent.
fn end_session(session: &Rc<RefCell<Session>>, db: &Db) {
    let mut s = session.borrow_mut();
    for (e, st) in s.entries.iter().zip(&s.status) {
        if *st == Status::Deleted {
            face_service::delete_face(db, e.face.id);
        }
    }
    s.entries.clear();
    s.status.clear();
    s.index = 0;
}

// ── Navigation helpers ─────────────────────────────────────────────

/// Move to the next pending face.  When none is left, stay put so the last
/// answer can still be seen and revised; Back ends the session.
fn advance(w: &slint::Weak<FaceTagWindow>, session: &Rc<RefCell<Session>>) {
    {
        let mut s = session.borrow_mut();
        if let Some(i) = next_pending(&s.status, s.index) {
            s.index = i;
        }
    }
    load_face(w, session);
}

/// Update window chrome and start async crop decode for the current entry.
fn load_face(w: &slint::Weak<FaceTagWindow>, session: &Rc<RefCell<Session>>) {
    let s = session.borrow();
    let i = s.index;
    let Some(e) = s.entries.get(i) else { return };
    let (face_id, bbox, path) = (e.face.id, e.face.bbox, e.path.clone());
    let pending = s.status.iter().filter(|st| **st == Status::Pending).count();
    let top = s.top_match(i);

    if let Some(win) = w.upgrade() {
        let progress = if pending == 0 {
            format!("Face {} / {} · all done", i + 1, s.entries.len())
        } else {
            format!("Face {} / {} · {pending} left", i + 1, s.entries.len())
        };
        win.set_progress_text(progress.into());
        win.set_face_panel_id(face_id as i32);
        win.set_face_name_entry(SharedString::new());
        win.set_face_suggestions(build_suggestions(&e.face.embedding, &s.known));
        win.set_status_text(s.status[i].label().into());
        match &top {
            Some((_, name, sim)) => {
                win.set_top_name(name.into());
                win.set_top_score(format!("{:.0}%", sim * 100.0).into());
                win.set_top_strong(*sim >= s.threshold);
            }
            None => {
                win.set_top_name(SharedString::new());
                win.set_top_score(SharedString::new());
                win.set_top_strong(false);
            }
        }
        win.set_has_box(false);
        win.set_loading(true);
        // Hand the keyboard back from the name field after an assignment.
        win.invoke_focus_keys();
    }

    let w = w.clone();
    std::thread::spawn(move || {
        let result = extract_crop_with_box(&path, bbox, CROP_PX);
        let _ = w.upgrade_in_event_loop(move |win| {
            // A slow decode for a face already stepped past must not land
            // over the one now on screen.
            if win.get_face_panel_id() != face_id as i32 {
                return;
            }
            match result {
                Ok((pixels, [x1, y1, x2, y2])) => {
                    let mut pb = SharedPixelBuffer::<Rgb8Pixel>::new(CROP_PX, CROP_PX);
                    pb.make_mut_bytes().copy_from_slice(&pixels);
                    win.set_face_crop(Image::from_rgb8(pb));
                    win.set_box_x1(x1);
                    win.set_box_y1(y1);
                    win.set_box_x2(x2);
                    win.set_box_y2(y2);
                    win.set_has_box(true);
                }
                Err(e) => tracing::warn!("face_tag: crop: {e:#}"),
            }
            win.set_loading(false);
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_pending_skips_handled_faces_and_wraps() {
        use Status::*;
        let st = [Pending, Deleted, Skipped, Pending, Assigned("A".into())];
        assert_eq!(next_pending(&st, 0), Some(3));
        // Past the last pending one, wrap to the earliest still open.
        assert_eq!(next_pending(&st, 3), Some(0));
        assert_eq!(next_pending(&[Deleted, Skipped], 0), None);
        assert_eq!(next_pending(&[], 0), None);
    }
}
