//! maple-ui — Slint UI for Maple.
//!
//! Navigation: persistent sidebar shell with Library and Import views embedded
//! in AppWindow.  Secondary windows (detail, settings, collections, face-tag,
//! import browser) are opened as separate OS windows from callbacks.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use maple_db::SearchQuery;

slint::include_modules!();

mod background;
mod collections_page;
mod date;
mod debug_compare;
mod detail;
mod device_source;
mod export;
mod face_crop;
mod face_overlay;
mod face_tag;
mod grid;
mod image_loader;
mod import;
mod import_page;
mod import_previews;
mod import_tournament;
mod library_page;
mod paging;
mod path_template_window;
mod people_page;
mod performance;
mod remote;
mod rep_crop;
mod services;
mod settings_window;
mod startup;
mod sync_pairing;
mod sync_status;
mod sync_supervisor;
pub mod thumbnail;
mod transforms;

use grid::LibraryGrid;

/// Shared handles built once at the top of [`run`] and passed to each
/// `wire_*` function instead of threading a dozen parameters through.
///
/// Every field is a cheap clone target (`Rc`/`Arc`/`Copy`), and the window is
/// held only as a [`slint::Weak`] — a callback that clones fields out of an
/// `AppCtx` therefore can't capture a strong `AppWindow` and leak the window
/// through a reference cycle.
pub(crate) struct AppCtx {
    db: Arc<Mutex<maple_db::Database>>,
    cache: Arc<maple_db::ThumbnailCache>,
    /// The shell window — weak, see the struct docs.
    window: slint::Weak<AppWindow>,
    grid: LibraryGrid,
    /// Tracks the query last passed to `grid.load()` (search text / person
    /// filter / …) so the date-view toggle can reload with it unchanged.
    current_query: Rc<RefCell<SearchQuery>>,
    /// The collection select-mode is currently "editing" — set by following a
    /// gallery card into a filtered Library view, or by clicking a sidebar
    /// dot while already in select-mode. Drives both the checkbox sync in
    /// `apply_marquee`/`apply_membership` and the sidebar/gallery highlight
    /// (`library-active-collection-id`). `None` outside select-mode or before
    /// a target has been picked.
    select_target: Rc<Cell<Option<i64>>>,
    /// See the closure built in [`run`].
    resync_selection: Rc<dyn Fn()>,
    /// In-memory memoization of gallery cover crops, mirroring the People
    /// page's own `CropCache` (see `rep_crop`) — separate instance since
    /// collections and persons are keyed independently.
    coll_crop_cache: rep_crop::CropCache,
    thumb_px: u32,
    thumb_quality: u8,
    /// Owns the sync listener or worker, whichever this device's role calls
    /// for, and restarts them when that changes.
    sync: Rc<sync_supervisor::SyncSupervisor>,
}

/// Boot the UI. Blocks until the window closes.
pub fn run() -> anyhow::Result<()> {
    let (settings, db) = startup::open()?;
    let db = Arc::new(Mutex::new(db));

    // Attached phones and cameras take a moment to enumerate, so start
    // listening now rather than when the import page first asks. Nothing
    // runs until the event loop drains the main queue.
    maple_device::start_watching();

    let cache_dir = settings.library_dir.join(".thumbcache");
    let cache = Arc::new(maple_db::ThumbnailCache::open(&cache_dir).or_else(|e| {
        tracing::warn!("Thumbnail cache unavailable at {}: {e}. Using a temporary cache.", cache_dir.display());
        maple_db::ThumbnailCache::temporary()
    })?);

    // Both background workers below change what the library contains without
    // anybody asking, so both have to say so: the grid is loaded once at
    // startup and would otherwise keep showing that reading until the user
    // navigated. `request_reload` is an in-place refresh, so a scan landing
    // while the user is deep in their library costs them nothing.
    let refresh: maple_db::LibraryChanged = Arc::new(|| {
        // Fires on a worker thread; Slint models may only be touched on the
        // event loop.
        let _ = slint::invoke_from_event_loop(grid::request_reload);
    });

    // Device staging moved under a hidden folder; carry the old one across
    // before anything scans, so each phone keeps its `.maple_seen.bin` (and
    // the staged originals stop sitting inside the default library).
    match maple_state::migrate_device_staging() {
        Ok(m) if m.moved > 0 || m.left > 0 => tracing::info!(
            "device staging: moved {} device folder(s), left {}",
            m.moved,
            m.left
        ),
        Ok(_) => {}
        Err(e) => tracing::warn!("device staging: migration failed: {e}"),
    }

    // Staged originals are downloads, not photographs. The staging folder is
    // hidden, which the scanner already skips; excluding it by path as well
    // covers a library_dir set to something the hidden rule does not reach,
    // and the legacy folder covers a migration that failed.
    // Every long-lived worker is owned here and stopped before `run` returns.
    let workers = maple_db::worker::Workers::new();

    // One filler for the library: it backfills EXIF metadata for any records
    // inserted since the last run, then waits for the scanner or an import to
    // wake it.
    let filler = maple_db::spawn_metadata_filler(db.clone(), Some(refresh.clone()))?;
    let metadata = filler.waker();
    workers.adopt(filler);

    workers.adopt(
        maple_db::LibraryScanner::new(db.clone(), settings.library_dir.clone(), Some(cache.clone()))
            .exclude_root(maple_state::device_staging_dir())
            .exclude_root(maple_state::legacy_device_staging_dir())
            .on_change(refresh)
            .metadata_filler(metadata.clone())
            .spawn()?,
    );

    // Hashes each companion raw once, so a sync transfer can verify it.
    workers.adopt(maple_db::spawn_raw_hasher(db.clone())?);

    if settings.stacks.enabled {
        workers.adopt(maple_db::spawn_hasher(db.clone(), settings.stacks.clone(), Some(cache.clone())));
    }
    background::install(background::Background { workers, metadata });

    let window = AppWindow::new()?;

    // ── Library grid ───────────────────────────────────────────────
    let grid = library_page::create_grid(&window, &settings, db.clone(), cache.clone());

    let current_query: Rc<RefCell<SearchQuery>> = Rc::new(RefCell::new(SearchQuery::default()));
    let select_target: Rc<Cell<Option<i64>>> = Rc::new(Cell::new(None));

    // Re-applies the active select-target's membership after a "same
    // context" grid reload (date-view toggle, `grid::request_reload` from
    // rotation/restructure) — those calls reload with the *same* query, not
    // a context switch, so unlike navigation they must not silently drop an
    // in-progress selection. No-op when select-mode is off or has no target.
    let resync_selection: Rc<dyn Fn()> = {
        let select_target = select_target.clone();
        let w = window.as_weak();
        Rc::new(move || {
            let Some(id) = select_target.get() else { return };
            let Some(win) = w.upgrade() else { return };
            if !win.get_library_select_mode() {
                return;
            }
            if win.get_library_membership_retry_id() < 0 {
                win.invoke_collections_set_select_target(id as i32);
            }
        })
    };

    // ── Sync ───────────────────────────────────────────────────────
    // Seeded from the stored role, so an installation that has never been set
    // up starts grey rather than claiming to be connecting to nothing.
    let (device_id, device_name, sync_role) = {
        let guard = maple_db::lock_db(&db);
        (
            guard.device_id().to_owned(),
            guard.device_name().unwrap_or_default(),
            guard.sync_role().unwrap_or_default(),
        )
    };
    let sync_status = maple_sync::SyncStatus::cell(sync_role);
    let trust = maple_sync::TrustStore::open_default(&device_id, &device_name)
        .unwrap_or_else(|err| {
            // Local editing can continue. Never pair or start a listener
            // against a different installation's temporary store.
            let reason = format!("Sync disabled. Cannot read the pairing file. {err:#}");
            tracing::error!("{reason}");
            maple_sync::TrustStore::unavailable(&device_id, &device_name, reason)
        });
    let trust = Arc::new(Mutex::new(trust));
    let sync = sync_supervisor::SyncSupervisor::new(
        db.clone(),
        trust,
        maple_sync::PairingSlot::new(),
        sync_status.clone(),
        sync_pairing::db_random(db.clone()),
        cache.clone(),
        settings.thumbnails.size,
        settings.thumbnails.quality,
    );

    let ctx = AppCtx {
        db: db.clone(),
        cache: cache.clone(),
        window: window.as_weak(),
        grid: grid.clone(),
        current_query: current_query.clone(),
        select_target: select_target.clone(),
        resync_selection: resync_selection.clone(),
        coll_crop_cache: Arc::new(Mutex::new(HashMap::new())),
        thumb_px: settings.thumbnails.size,
        thumb_quality: settings.thumbnails.quality,
        sync: sync.clone(),
    };

    // Let other windows (rotation, library restructure, …) request a grid
    // reload without needing `grid`/`current_query` threaded through their
    // own constructors — see `grid::request_reload`.
    grid::register(&grid, resync_selection);

    // Installs the paging feed and loads the first page — everything the
    // initial `load` can reach must already be wired at this point.
    library_page::wire_grid(&window, &ctx);

    // ── Collections page ───────────────────────────────────────────
    collections_page::wire(&window, &ctx);

    // ── People page ────────────────────────────────────────────────
    people_page::wire(&window, &ctx);

    // ── Library navigation (sidebar, filter chip, search, tiles) ────
    library_page::wire_navigation(&window, &ctx);

    // ── Library mass-select ────────────────────────────────────────
    library_page::wire_mass_select(&window, &ctx);

    // ── Import page ────────────────────────────────────────────────
    import_page::wire(&window, &ctx);

    // ── AI / Faces toggles ─────────────────────────────────────────
    let face_tagger = wire_toggles(&window, &ctx);

    // ── Theme propagation ──────────────────────────────────────────
    wire_theme(&window);

    // ── Other secondary windows ────────────────────────────────────
    wire_secondary_windows(&window, &ctx);

    // ── Collection export ──────────────────────────────────────────
    export::init(&window, cache.clone());
    wire_export(&window, &ctx);

    // ── Sync status pill ───────────────────────────────────────────
    // Held for the life of `run`: a `slint::Timer` that is dropped stops, so
    // letting this handle fall out of scope would freeze the pill on whatever
    // it showed at startup.
    let _sync_pill = sync_status::wire(&window, sync_status, sync.clone(), maple_sync::now_ms);

    // Starts the listener or the worker, per the stored role. After
    // `grid::register`, because a first pass can finish before `run()` does
    // and calls `request_reload`.
    sync.restart();

    let _performance = performance::start();
    window.run()?;

    // The listener and the worker both hold the database mutex during a
    // merge; stopping them before `run` returns keeps one from being
    // mid-transaction while the connection is torn down.
    sync.stop();
    // A copy stops after its current file and still records what it copied.
    import::cancel_copy();
    if let Some(tagger) = face_tagger.lock().unwrap_or_else(|e| e.into_inner()).tagger.take() {
        background::adopt(tagger.into_worker());
    }
    background::shutdown();
    Ok(())
}

/// The running face tagger, if detection is on, and a count of toggles.
///
/// The model loads on a helper thread. A toggle while it loads bumps the
/// generation, so the helper discards a tagger nobody wants any more instead
/// of installing it after detection was switched off.
#[derive(Default)]
struct FaceTaggerSlot {
    tagger: Option<maple_db::FaceTagger>,
    generation: u64,
}

/// Wire the header toggles that drive background work and the grid layout.
/// Returns the face tagger slot, which `run` stops at exit.
fn wire_toggles(window: &AppWindow, ctx: &AppCtx) -> Arc<Mutex<FaceTaggerSlot>> {
    let face_tagger: Arc<Mutex<FaceTaggerSlot>> = Arc::default();

    window.on_toggle_ai(|| {
        tracing::info!("AI tagging toggle — wiring for phase 2");
    });

    window.on_toggle_date_view({
        let w = ctx.window.clone();
        let grid = ctx.grid.clone();
        let current_query = ctx.current_query.clone();
        let resync_selection = ctx.resync_selection.clone();
        move || {
            let Some(w) = w.upgrade() else { return };
            let on = !w.get_date_view_on();
            w.set_date_view_on(on);
            grid.set_date_view(on);
            grid.load(current_query.borrow().clone());
            resync_selection();
        }
    });

    // "Hide Remote": rows whose files live on a device this one cannot ask.
    //
    // A filter on the query rather than a filter on the model, so it survives
    // paging — the grid loads 500 rows at a time, and hiding them per page
    // would leave the count, the paging and the date groups all describing a
    // different set from the one on screen.
    window.on_toggle_local_only({
        let w = ctx.window.clone();
        let grid = ctx.grid.clone();
        let current_query = ctx.current_query.clone();
        let resync_selection = ctx.resync_selection.clone();
        move || {
            let Some(w) = w.upgrade() else { return };
            let on = !w.get_local_only_on();
            w.set_local_only_on(on);
            current_query.borrow_mut().local_only = on;
            grid.load(current_query.borrow().clone());
            resync_selection();
        }
    });

    // "Lost": relayed photos no device can supply any more. Same reasoning as
    // "Hide Remote" for filtering the query rather than the model.
    window.on_toggle_lost_only({
        let w = ctx.window.clone();
        let grid = ctx.grid.clone();
        let current_query = ctx.current_query.clone();
        let resync_selection = ctx.resync_selection.clone();
        move || {
            let Some(w) = w.upgrade() else { return };
            let on = !w.get_lost_only_on();
            w.set_lost_only_on(on);
            current_query.borrow_mut().lost_only = on;
            grid.load(current_query.borrow().clone());
            resync_selection();
        }
    });

    // The user's decision to give up on lost photos. Tombstoned, so every
    // paired device drops them too; the database re-checks that each one is
    // still lost, so a file found again since the grid was drawn survives.
    window.on_remove_lost_photos({
        let w = ctx.window.clone();
        let db = ctx.db.clone();
        let grid = ctx.grid.clone();
        let current_query = ctx.current_query.clone();
        let resync_selection = ctx.resync_selection.clone();
        move || {
            let removed = {
                let guard = maple_db::lock_db(&db);
                guard.lost_photo_ids().and_then(|ids| guard.remove_lost_photos(&ids))
            };
            match removed {
                Ok(n) => tracing::info!("Removed {n} lost photos"),
                Err(err) => tracing::warn!("Cannot remove lost photos: {err:#}"),
            }
            if let Some(w) = w.upgrade() {
                w.set_lost_only_on(false);
            }
            current_query.borrow_mut().lost_only = false;
            grid.load(current_query.borrow().clone());
            resync_selection();
        }
    });

    window.on_toggle_faces({
        let w = ctx.window.clone();
        let db = ctx.db.clone();
        let face_tagger = face_tagger.clone();
        move || {
            let Some(w) = w.upgrade() else { return };
            let generation = {
                let mut slot = face_tagger.lock().unwrap_or_else(|e| e.into_inner());
                slot.generation += 1;
                // Dropping the tagger asks it to stop after the current image.
                slot.tagger = None;
                slot.generation
            };
            if w.get_faces_on() {
                w.set_faces_on(false);
                return;
            }
            w.set_faces_on(true);
            let db = db.clone();
            let face_tagger = face_tagger.clone();
            std::thread::spawn(move || {
                let settings = maple_state::Settings::load();
                if !settings.face.models_available() {
                    tracing::warn!("Detect Faces: no face model configured");
                    return;
                }
                let device: maple_db::models::ModelDevice =
                    settings.face.device.parse().unwrap_or_default();
                match maple_db::FaceDetector::with_device(
                    &settings.face.detector_model,
                    settings.face.embedder_path(),
                    &device,
                    settings.face.detector_type,
                    None,
                ) {
                    Ok(detector) => {
                        let mut slot = face_tagger.lock().unwrap_or_else(|e| e.into_inner());
                        if slot.generation == generation {
                            slot.tagger = Some(maple_db::spawn_face_tagger(db, detector));
                        }
                    }
                    Err(e) => tracing::error!("Detect Faces: failed to load model: {e}"),
                }
            });
        }
    });
    face_tagger
}

/// Fan a theme change out to every secondary window that may be open.
fn wire_theme(window: &AppWindow) {
    window.on_theme_toggled(|is_dark| {
        settings_window::set_dark(is_dark);
        detail::set_dark(is_dark);
        debug_compare::set_dark(is_dark);
        import::set_dark(is_dark);
        path_template_window::set_dark(is_dark);
        export::set_dark(is_dark);
    });
}

/// "Export collection…" in the Library header: snapshot what the user is
/// looking at and open the setup modal. The member list comes from the
/// database rather than from the grid, which pages and collapses stacks.
fn wire_export(window: &AppWindow, ctx: &AppCtx) {
    window.on_library_export_collection({
        let db = ctx.db.clone();
        let grid = ctx.grid.clone();
        let current_query = ctx.current_query.clone();
        let select_target = ctx.select_target.clone();
        let w = ctx.window.clone();
        move || {
            let Some(win) = w.upgrade() else { return };
            let cid = win.get_library_collection_view_id() as i64;
            if cid < 0 {
                return;
            }
            let order = if win.get_date_view_on() {
                maple_db::SearchOrder::TakenDesc
            } else {
                maple_db::SearchOrder::AddedDesc
            };
            let local_only = current_query.borrow().local_only;
            let snapshot = {
                let g = maple_db::lock_db(&db);
                export::setup::collection_snapshot(g.collection_by_id(cid), || {
                    g.collection_export_members(cid, order, false)
                })
            };
            let (name, members) = match snapshot {
                Ok(snapshot) => snapshot,
                Err(err) => {
                    tracing::warn!("Failed to prepare collection {cid} for export: {err:#}");
                    win.set_export_read_error(err.to_string().into());
                    return;
                }
            };
            win.set_export_read_error(Default::default());
            // In select-mode the ticks describe a subset only when they are
            // not simply mirroring this collection's own membership.
            let selected = (win.get_library_select_mode() && select_target.get() != Some(cid))
                .then(|| grid.selected_ids())
                .filter(|ids| !ids.is_empty());
            export::setup::open(
                export::setup::SetupInput {
                    collection_id: cid,
                    collection_name: name,
                    members,
                    local_only,
                    selected,
                    library_dir: maple_state::Settings::load().library_dir,
                },
                win.get_dark(),
            );
        }
    });
    // The header's queue indicator reopens the session's review window,
    // which is also where the queue is paused, retried and cancelled.
    window.on_export_queue_clicked({
        let w = ctx.window.clone();
        move || export::review::open(w.upgrade().is_some_and(|w| w.get_dark()))
    });
}

/// Wire the buttons that open a separate top-level window.
fn wire_secondary_windows(window: &AppWindow, ctx: &AppCtx) {
    window.on_settings_clicked({
        let db = ctx.db.clone();
        let cache = ctx.cache.clone();
        let sync = ctx.sync.clone();
        let w = ctx.window.clone();
        move || {
            let is_dark = w.upgrade().map(|w| w.get_dark()).unwrap_or(false);
            settings_window::open(db.clone(), cache.clone(), sync.clone(), is_dark);
        }
    });
    window.on_tag_faces_clicked({
        let db = ctx.db.clone();
        move || face_tag::open(db.clone())
    });
    window.on_debug_clicked(|| tracing::info!("debug — placeholder"));
}
