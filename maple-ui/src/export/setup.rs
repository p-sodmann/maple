//! The export setup modal: scope, mode, destination, naming, format,
//! metadata and initial enhancement, with a preflight that explains anything
//! that would stop the export before a single job exists.
//!
//! Rust owns every value. Each control reports an edit, [`push`] writes the
//! whole state back, and the primary button is enabled only when the
//! preflight has no blocking finding — so cancelling, or closing the window,
//! leaves no trace beyond the remembered preferences of a *confirmed* setup.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use anyhow::Context;
use maple_export::enhance_env::{EnhanceEnv, Readiness};
use maple_export::naming::{render_stem, TOKENS};
use maple_export::preflight::{check_destination, source_status, Unavailable};
use maple_export::store::Prefs;
use maple_export::{
    scope_choices, Edits, Mode, OutputFormat, OutputSettings, ScopeChoice, ScopeKind, ScopeMember,
    Session, SourceRef, SrBackend,
};
use slint::{ComponentHandle, ModelRc, SharedString, VecModel};

use crate::{ExportSetupWindow, Notice, ScopeOption};

/// Both reads run under the caller's library lock. Only a successful
/// listing may reach the setup window's empty-collection preflight.
pub(crate) fn collection_snapshot(
    lookup: anyhow::Result<Option<maple_db::Collection>>,
    list: impl FnOnce() -> anyhow::Result<Vec<maple_db::LibraryImage>>,
) -> anyhow::Result<(String, Vec<maple_db::LibraryImage>)> {
    let collection = lookup
        .context("Couldn’t read this collection for export.")?
        .context("This collection no longer exists. Choose another collection to export.")?;
    let members = list().context("Couldn’t read this collection’s photos for export.")?;
    Ok((collection.name, members))
}

/// Everything the Library knows when the user asks to export.
pub(crate) struct SetupInput {
    pub collection_id: i64,
    pub collection_name: String,
    /// Whole collection, display order, stacks expanded.
    pub members: Vec<maple_db::LibraryImage>,
    /// "Hide Remote" is on.
    pub local_only: bool,
    /// Grid selection when it describes a subset of this collection.
    pub selected: Option<Vec<i64>>,
    pub library_dir: PathBuf,
}

struct SetupState {
    collection_id: i64,
    collection_name: String,
    sources: Vec<SourceRef>,
    choices: Vec<ScopeChoice>,
    scope_index: usize,
    mode: Mode,
    output: OutputSettings,
    defaults: Edits,
    library_dir: PathBuf,
    env: Option<EnhanceEnv>,
    /// `None` while the background check is still running.
    unavailable: Option<HashMap<i64, Unavailable>>,
    /// Bumped per open, so a slow check from a previous open is ignored.
    generation: u64,
}

struct SetupHandle {
    window: ExportSetupWindow,
    state: Rc<RefCell<Option<SetupState>>>,
}

thread_local! {
    static SETUP: RefCell<Option<SetupHandle>> = const { RefCell::new(None) };
}

const SCALES: [f32; 3] = [1.0, 2.0, 4.0];

/// Library row → the immutable identity a session stores.
pub(crate) fn source_ref(img: &maple_db::LibraryImage) -> SourceRef {
    SourceRef {
        image_id: img.id,
        hash: img.hash.map(|h| h.iter().map(|b| format!("{b:02x}")).collect()).unwrap_or_default(),
        path: img.path.clone(),
        raw_path: img.raw_path.clone(),
        filename: img
            .meta
            .filename
            .clone()
            .or_else(|| img.path.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_default(),
        remote: img.locality == maple_db::Locality::Remote,
        origin_device: img.origin_device.clone(),
        taken_at: img.meta.taken_at,
        width: img.meta.width.and_then(|w| u32::try_from(w).ok()),
        height: img.meta.height.and_then(|h| u32::try_from(h).ok()),
        orientation: img.meta.orientation.and_then(|o| u8::try_from(o).ok()).filter(|o| (1..=8).contains(o)).unwrap_or(1),
    }
}

/// Open (or re-target) the setup modal for one collection.
pub(crate) fn open(input: SetupInput, is_dark: bool) {
    let members: Vec<ScopeMember> = input
        .members
        .iter()
        .map(|m| ScopeMember {
            id: m.id,
            stack_id: m.stack_id,
            local: m.locality == maple_db::Locality::Local,
        })
        .collect();
    let choices = scope_choices(&members, input.local_only, input.selected.as_deref());
    let sources: Vec<SourceRef> = input.members.iter().map(source_ref).collect();

    let prefs = super::with(|m| m.store.load_prefs());
    let mut output = prefs.output;
    if output.dir.as_os_str().is_empty() {
        output.dir = directories::UserDirs::new()
            .and_then(|u| u.picture_dir().map(Path::to_path_buf))
            .unwrap_or_default();
    }

    if SETUP.with(|s| s.borrow().is_none()) {
        match build() {
            Ok(h) => SETUP.with(|s| *s.borrow_mut() = Some(h)),
            Err(e) => {
                tracing::error!("export: could not build the setup window: {e}");
                return;
            }
        }
    }

    let generation = SETUP.with(|s| {
        let guard = s.borrow();
        let h = guard.as_ref().expect("built above");
        let mut st = h.state.borrow_mut();
        let generation = st.as_ref().map_or(1, |s| s.generation + 1);
        *st = Some(SetupState {
            collection_id: input.collection_id,
            collection_name: input.collection_name,
            sources: sources.clone(),
            choices,
            // A narrower scope the user set up on purpose is the likelier
            // intent: start on the selection, then the visible subset.
            scope_index: 0,
            mode: prefs.mode,
            output,
            defaults: prefs.defaults,
            library_dir: input.library_dir,
            env: super::enhance::locate(),
            unavailable: None,
            generation,
        });
        if let Some(st) = st.as_mut() {
            st.scope_index = st
                .choices
                .iter()
                .position(|c| c.kind == ScopeKind::Selected)
                .or_else(|| st.choices.iter().position(|c| c.kind == ScopeKind::Visible))
                .unwrap_or(0);
        }
        generation
    });

    // Source availability stats every file — off the UI thread.
    let relay = crate::remote::blobs().has_master();
    std::thread::spawn(move || {
        let found: HashMap<i64, Unavailable> = sources
            .iter()
            .filter_map(|s| {
                source_status(s, relay, |p| p.is_file(), maple_import::is_raw_format)
                    .err()
                    .map(|e| (s.image_id, e))
            })
            .collect();
        let _ = slint::invoke_from_event_loop(move || {
            with_state(|st| {
                if st.generation == generation {
                    st.unavailable = Some(found);
                }
            });
            push_current();
        });
    });

    SETUP.with(|s| {
        if let Some(h) = s.borrow().as_ref() {
            h.window.set_dark(is_dark);
            if let Err(e) = h.window.show() {
                tracing::error!("export: could not show the setup window: {e}");
            }
        }
    });
    push_current();
}

pub(crate) fn set_dark(dark: bool) {
    SETUP.with(|s| {
        if let Some(h) = s.borrow().as_ref() {
            h.window.set_dark(dark);
        }
    });
}

fn with_state(f: impl FnOnce(&mut SetupState)) {
    SETUP.with(|s| {
        if let Some(h) = s.borrow().as_ref()
            && let Some(st) = h.state.borrow_mut().as_mut() {
                f(st);
            }
    });
}

fn push_current() {
    SETUP.with(|s| {
        if let Some(h) = s.borrow().as_ref()
            && let Some(st) = h.state.borrow().as_ref() {
                push(&h.window, st);
            }
    });
}

fn build() -> Result<SetupHandle, slint::PlatformError> {
    let window = ExportSetupWindow::new()?;
    let state: Rc<RefCell<Option<SetupState>>> = Rc::new(RefCell::new(None));

    // Every edit: mutate, then repaint from state.
    let edit = |state: &Rc<RefCell<Option<SetupState>>>, w: &slint::Weak<ExportSetupWindow>, f: &dyn Fn(&mut SetupState)| {
        if let Some(st) = state.borrow_mut().as_mut() {
            f(st);
        }
        if let (Some(win), Some(st)) = (w.upgrade(), state.borrow().as_ref()) {
            push(&win, st);
        }
    };

    macro_rules! on {
        ($method:ident, |$st:ident $(, $arg:ident : $ty:ty)*| $body:expr) => {{
            let state = state.clone();
            let w = window.as_weak();
            window.$method(move |$($arg: $ty),*| edit(&state, &w, &|$st: &mut SetupState| { $body; }));
        }};
    }

    on!(on_scope_chosen, |st, i: i32| st.scope_index = (i.max(0) as usize).min(st.choices.len().saturating_sub(1)));
    on!(on_mode_chosen, |st, i: i32| st.mode = if i == 1 { Mode::Automatic } else { Mode::Interactive });
    on!(on_template_edited, |st, t: SharedString| st.output.naming = t.to_string());
    on!(on_format_chosen, |st, i: i32| st.output.format = OutputFormat::ALL[(i.clamp(0, 3)) as usize]);
    on!(on_quality_edited, |st, v: f32| st.output.quality = v.round().clamp(1.0, 100.0) as u8);
    on!(on_keep_exif_toggled, |st, v: bool| st.output.metadata.keep_exif = v);
    on!(on_strip_gps_toggled, |st, v: bool| st.output.metadata.strip_gps = v);
    on!(on_denoise_edited, |st, v: f32| st.defaults.enhancement.denoise = (v / 100.0).clamp(0.0, 1.0));
    on!(on_backend_chosen, |st, i: i32| st.defaults.enhancement.backend = SrBackend::ALL[(i.clamp(0, 3)) as usize]);
    on!(on_scale_chosen, |st, i: i32| st.defaults.size.scale = SCALES[(i.clamp(0, 2)) as usize]);
    on!(on_max_edge_edited, |st, t: SharedString| st.defaults.size.max_edge = t.trim().parse::<u32>().ok().filter(|n| *n > 0));

    window.on_browse_dest({
        let state = state.clone();
        let w = window.as_weak();
        move || {
            let start = state.borrow().as_ref().map(|s| s.output.dir.clone()).unwrap_or_default();
            let mut dlg = rfd::FileDialog::new().set_title("Choose export folder");
            if start.is_dir() {
                dlg = dlg.set_directory(&start);
            }
            if let Some(dir) = dlg.pick_folder() {
                edit(&state, &w, &|st: &mut SetupState| st.output.dir = dir.clone());
            }
        }
    });

    window.on_cancel({
        let state = state.clone();
        let w = window.as_weak();
        move || {
            // Creates nothing: the session only exists once confirmed.
            *state.borrow_mut() = None;
            if let Some(w) = w.upgrade() {
                let _ = w.hide();
            }
        }
    });
    window.window().on_close_requested({
        let state = state.clone();
        move || {
            *state.borrow_mut() = None;
            slint::CloseRequestResponse::HideWindow
        }
    });

    window.on_submit({
        let state = state.clone();
        let w = window.as_weak();
        move || {
            let Some(st) = state.borrow_mut().take() else { return };
            let check = preflight(&st);
            if check.blocked {
                // Should be unreachable (the button is disabled), but never
                // create jobs past a blocking finding.
                *state.borrow_mut() = Some(st);
                return;
            }
            let session = build_session(&st, &check.exportable);
            super::with(|m| {
                let prefs = Prefs { output: st.output.clone(), defaults: st.defaults, mode: st.mode };
                if let Err(e) = m.store.save_prefs(&prefs) {
                    tracing::warn!("export: could not save preferences: {e}");
                }
            });
            if let Some(w) = w.upgrade() {
                let _ = w.hide();
            }
            super::begin(session);
        }
    });

    Ok(SetupHandle { window, state })
}

struct Preflight {
    notices: Vec<Notice>,
    blocked: bool,
    /// Indices into `sources` that will be exported, in order.
    exportable: Vec<usize>,
}

fn notice(level: i32, text: impl Into<String>) -> Notice {
    Notice { level, text: SharedString::from(text.into()) }
}

fn preflight(st: &SetupState) -> Preflight {
    let mut notices = Vec::new();
    let mut blocked = false;

    let chosen: Vec<i64> = st.choices.get(st.scope_index).map(|c| c.ids.clone()).unwrap_or_default();
    let index_of: HashMap<i64, usize> = st.sources.iter().enumerate().map(|(i, s)| (s.image_id, i)).collect();
    let mut exportable: Vec<usize> = Vec::new();

    if chosen.is_empty() {
        notices.push(notice(2, "This collection has no photos to export."));
        blocked = true;
    }

    match &st.unavailable {
        None => {
            notices.push(notice(0, "Checking that every photo can be read…"));
            blocked = true;
        }
        Some(bad) => {
            let mut reasons: HashMap<&'static str, Vec<&str>> = HashMap::new();
            for id in &chosen {
                let Some(&i) = index_of.get(id) else { continue };
                match bad.get(id) {
                    None => exportable.push(i),
                    Some(why) => reasons.entry(why.reason()).or_default().push(&st.sources[i].filename),
                }
            }
            let skipped: usize = reasons.values().map(Vec::len).sum();
            if skipped > 0 {
                let mut parts: Vec<String> = reasons
                    .iter()
                    .map(|(why, names)| {
                        let sample: Vec<&str> = names.iter().take(3).copied().collect();
                        let more = if names.len() > 3 { format!(" and {} more", names.len() - 3) } else { String::new() };
                        format!("{} {why}: {}{more}", names.len(), sample.join(", "))
                    })
                    .collect();
                parts.sort();
                notices.push(notice(
                    1,
                    format!(
                        "{skipped} of {} photos will be left out — {}.",
                        chosen.len(),
                        parts.join("; ")
                    ),
                ));
            }
            if exportable.is_empty() && !chosen.is_empty() {
                notices.push(notice(2, "None of these photos can be read on this device."));
                blocked = true;
            }
        }
    }

    if let Err(e) = check_destination(&st.output.dir, Some(&st.library_dir)) {
        notices.push(notice(2, e));
        blocked = true;
    }

    let enh = &st.defaults.enhancement;
    match &st.env {
        None if enh.needs_worker() => {
            notices.push(notice(2, super::enhance::not_installed_message()));
            blocked = true;
        }
        None => notices.push(notice(0, "Plain export — no Python or AI models needed.")),
        Some(env) => {
            for r in env.check(enh) {
                match r {
                    Readiness::Missing(m) => {
                        notices.push(notice(2, m));
                        blocked = true;
                    }
                    Readiness::Download(m) => notices.push(notice(1, m)),
                }
            }
        }
    }
    if enh.needs_worker() && st.mode == Mode::Interactive {
        notices.push(notice(0, "Enhancement runs after Export & Next — editing previews never run a model."));
    }

    Preflight { notices, blocked, exportable }
}

fn build_session(st: &SetupState, exportable: &[usize]) -> Session {
    let id = format!(
        "s-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or_default()
    );
    let sources = exportable.iter().map(|&i| st.sources[i].clone()).collect();
    let scope = st.choices.get(st.scope_index).map_or(ScopeKind::Collection, |c| c.kind);
    let mut defaults = st.defaults;
    // Automatic mode keeps the original framing by definition.
    if st.mode == Mode::Automatic {
        defaults.geometry = Default::default();
    }
    Session::new(id, st.collection_id, st.collection_name.clone(), scope, st.mode, sources, defaults, st.output.clone())
}

fn scope_label(kind: ScopeKind) -> &'static str {
    match kind {
        ScopeKind::Collection => "Whole collection",
        ScopeKind::Visible => "Visible photos (Hide Remote on)",
        ScopeKind::Selected => "Selected photos",
    }
}

fn push(win: &ExportSetupWindow, st: &SetupState) {
    let check = preflight(st);

    let scopes: Vec<ScopeOption> = st
        .choices
        .iter()
        .map(|c| ScopeOption { label: scope_label(c.kind).into(), count: c.ids.len() as i32 })
        .collect();
    win.set_collection_name(SharedString::from(st.collection_name.as_str()));
    win.set_scopes(ModelRc::new(VecModel::from(scopes)));
    win.set_scope_index(st.scope_index as i32);
    win.set_mode(if st.mode == Mode::Automatic { 1 } else { 0 });

    win.set_dest_dir(SharedString::from(st.output.dir.to_string_lossy().as_ref()));
    win.set_filename_template(SharedString::from(st.output.naming.as_str()));
    win.set_naming_help(SharedString::from(
        TOKENS.iter().map(|(t, d)| format!("{t} {d}")).collect::<Vec<_>>().join(" · "),
    ));
    let preview = check.exportable.first().map(|&i| {
        let src = &st.sources[i];
        let stem = render_stem(&st.output.naming, src, &st.collection_name, 0, check.exportable.len());
        format!("{} → {stem}.{}", src.filename, st.output.format.extension())
    });
    win.set_filename_preview(SharedString::from(preview.unwrap_or_default()));
    win.set_format_index(OutputFormat::ALL.iter().position(|f| *f == st.output.format).unwrap_or(0) as i32);
    win.set_format_uses_quality(st.output.format.uses_quality());
    win.set_quality(st.output.quality as f32);
    win.set_keep_exif(st.output.metadata.keep_exif);
    win.set_strip_gps(st.output.metadata.strip_gps);

    let enh = &st.defaults.enhancement;
    win.set_ai_available(st.env.is_some());
    win.set_denoise((enh.denoise * 100.0).round());
    win.set_backend_index(SrBackend::ALL.iter().position(|b| *b == enh.backend).unwrap_or(0) as i32);
    win.set_scale_index(SCALES.iter().position(|s| *s == st.defaults.size.scale).unwrap_or(0) as i32);
    win.set_max_edge(SharedString::from(st.defaults.size.max_edge.map(|n| n.to_string()).unwrap_or_default()));
    win.set_backend_note(SharedString::from(match enh.backend {
        SrBackend::Off => "Off resizes only — no model runs.".to_owned(),
        SrBackend::RealEsrgan => "Real-ESRGAN: fast, faithful upscaling.".to_owned(),
        SrBackend::SeedVr2 => "SeedVR2: generative; can invent detail. 1× still runs the model.".to_owned(),
        SrBackend::Kandinsky => format!(
            "Kandinsky: generative; creativity {} and guard {} px by default. 1× still runs the model.",
            enh.kandinsky.creativity, enh.kandinsky.guard
        ),
    }));

    win.set_notices(ModelRc::new(VecModel::from(check.notices)));
    win.set_can_submit(!check.blocked);
    let n = check.exportable.len();
    let photos = if n == 1 { "1 photo".to_owned() } else { format!("{n} photos") };
    win.set_primary_label(SharedString::from(match st.mode {
        Mode::Interactive => format!("Review {photos}"),
        Mode::Automatic => format!("Export {photos}"),
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_or_unreadable_collection_stops_before_listing() {
        let missing = collection_snapshot(Ok(None), || panic!("collection disappeared")).unwrap_err();
        let failure = collection_snapshot(Err(anyhow::anyhow!("database unavailable")), || {
            panic!("collection lookup failed")
        }).unwrap_err();
        assert!(missing.to_string().contains("no longer exists"));
        assert!(failure.to_string().contains("Couldn’t read"));
        assert_eq!(failure.root_cause().to_string(), "database unavailable");
    }

    #[test]
    fn failed_listing_can_be_retried_and_empty_is_a_valid_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let db = maple_db::Database::open(&dir.path().join("library.db")).unwrap();
        let id = db.create_collection("Walk", "#3584e4", None).unwrap();
        let failure = collection_snapshot(db.collection_by_id(id), || {
            anyhow::bail!("unreadable member")
        }).unwrap_err();
        assert_eq!(failure.root_cause().to_string(), "unreadable member");
        let (name, members) = collection_snapshot(db.collection_by_id(id), || {
            db.collection_export_members(id, maple_db::SearchOrder::AddedDesc, false)
        }).unwrap();
        assert_eq!(name, "Walk");
        assert!(members.is_empty());
    }

    fn state(n: usize, dir: &Path) -> SetupState {
        let sources: Vec<SourceRef> = (0..n)
            .map(|i| SourceRef {
                image_id: i as i64 + 1,
                hash: String::new(),
                path: PathBuf::from(format!("/lib/IMG_{i}.JPG")),
                raw_path: None,
                filename: format!("IMG_{i}.JPG"),
                remote: false,
                origin_device: None,
                taken_at: None,
                width: None,
                height: None,
                orientation: 1,
            })
            .collect();
        let members: Vec<ScopeMember> =
            sources.iter().map(|s| ScopeMember { id: s.image_id, stack_id: None, local: true }).collect();
        let mut output = OutputSettings::default();
        output.dir = dir.to_path_buf();
        SetupState {
            collection_id: 1,
            collection_name: "Walk".into(),
            choices: scope_choices(&members, false, None),
            sources,
            scope_index: 0,
            mode: Mode::Interactive,
            output,
            defaults: Edits::default(),
            library_dir: PathBuf::from("/nonexistent-library"),
            env: None,
            unavailable: Some(HashMap::new()),
            generation: 1,
        }
    }

    #[test]
    fn a_missing_source_is_left_out_but_does_not_block() {
        let d = tempfile::tempdir().unwrap();
        let mut st = state(3, d.path());
        st.unavailable = Some(HashMap::from([(2, Unavailable::Missing)]));
        let p = preflight(&st);
        assert!(!p.blocked, "{:?}", p.notices);
        assert_eq!(p.exportable, vec![0, 2]);
        assert!(p.notices.iter().any(|n| n.level == 1 && n.text.contains("IMG_1.JPG")));
    }

    #[test]
    fn ai_settings_without_python_block_but_plain_export_does_not() {
        let d = tempfile::tempdir().unwrap();
        let mut st = state(1, d.path());
        assert!(!preflight(&st).blocked);
        st.defaults.enhancement.backend = SrBackend::Kandinsky;
        let p = preflight(&st);
        assert!(p.blocked);
        assert!(p.notices.iter().any(|n| n.text.contains("plain export")));
    }

    #[test]
    fn an_unchecked_or_empty_session_cannot_be_submitted() {
        let d = tempfile::tempdir().unwrap();
        let mut st = state(1, d.path());
        st.unavailable = None;
        assert!(preflight(&st).blocked);
        let st = state(0, d.path());
        assert!(preflight(&st).blocked);
    }

    #[test]
    fn an_unwritable_destination_blocks() {
        let st = state(1, Path::new("/definitely/not/here"));
        assert!(preflight(&st).blocked);
    }

    #[test]
    fn automatic_sessions_keep_the_original_framing() {
        let d = tempfile::tempdir().unwrap();
        let mut st = state(2, d.path());
        st.mode = Mode::Automatic;
        st.defaults.geometry.angle_deg = 4.0;
        let s = build_session(&st, &[1]);
        assert_eq!(s.sources.len(), 1);
        assert_eq!(s.sources[0].filename, "IMG_1.JPG");
        assert_eq!(s.defaults.geometry, Default::default());
    }
}
