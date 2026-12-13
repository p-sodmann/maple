# Maple collection export

Implementation plan for the [collection export design](docs/collection-export.md).
Each numbered step is a separate work item. Check it off after its verification passes.

**Core behavior.** The user can rotate a photo by 5°, crop it, adjust its appearance
and choose super-resolution settings in one view. **Export & Next** queues the
current photo and immediately opens the next one. Originals remain unchanged.

## User workflow

1. Open a collection in the Library and choose **Export collection…**.
2. Confirm the scope, destination, naming, format, quality and metadata policy.
3. Choose **Interactive** or **Automatic** and set the initial enhancement options.
4. In Automatic mode, review the count and choose **Export all**. Maple queues
   the photos with shared settings and their original framing. Continue at step 8.
5. In Interactive mode, choose **Review photos**. Rotate, straighten and crop
   the current photo. Check the planned output dimensions.
6. Adjust temperature, brightness, contrast and enhancement in the same view.
   Optionally apply those settings to the remaining unreviewed photos.
7. Choose **Export & Next** or **Skip**. Repeat until **Export & Finish**.
8. Monitor the queue, retry failures and open the destination folder.

## Phase 1 — Collection and session setup

### 1. [x] Add the collection export action

- Show **Export collection…** in the Library toolbar when a collection is active.
  Wire the Slint callback in [app.slint](maple-ui/ui/app.slint) through the
  [collection controller](maple-ui/src/collections_page.rs).
- Load all members in display order, including members of collapsed stacks.
  The collection detail preview is limited to 12 items.
- Show the collection name and exact count. If a selection or filter is active,
  distinguish the whole collection from the selected or visible subset.

**Verify** with an empty collection, a collection containing more than 12 photos
and a filtered collection with a collapsed stack. The count must match the export list.

### 2. [x] Define the session, draft and job records

- Add a proposed `maple-export` Rust crate for export logic independent of Slint.
- Store the ordered source IDs, hashes, session defaults and current position.
  Freeze membership when the user confirms the session.
- Keep one editable draft per photo. Each submission creates a separate job
  with its own ID, source identity, edit settings and reserved destination.
- Store references and settings only. Load pixel buffers when needed.

**Verify** that changing a draft or collection after submission leaves existing
jobs and their order unchanged.

### 3. [x] Build the export setup modal

- Offer **Interactive** and **Automatic** with a short description of each.
- Add a destination picker, filename preview, JPEG, PNG, WebP and 16-bit TIFF.
  Show quality only for formats that use it. Offer metadata and GPS controls.
- Show initial restoration, model, scale and maximum-edge settings. Allow
  export without AI or a Python installation.
- Check destination access, source availability and model readiness. Explain
  missing dependencies and any first-run download before submission.
- Reserve unique names across pending jobs and existing files. Never overwrite
  an original or an existing export.

**Verify** duplicate stems, an unwritable folder, a missing source and unavailable
AI dependencies. Cancelling setup must create no export jobs.

## Phase 2 — Interactive editor

### 4. [x] Build the review window

- Open a resizable Slint window with a large preview, right-hand controls,
  filmstrip, photo index, filename, output dimensions and queue progress.
- Load previews asynchronously using the patterns in
  [image_loader.rs](maple-ui/src/image_loader.rs). Ignore stale results after
  navigation. Preload the next preview when practical.
- Add **Fit**, **100%**, **Hold for original**, **Back**, **Skip** and **Reset**.
  Keep framing aligned during before/after comparison.
- Label the editing preview clearly. Moving sliders must never trigger model inference.

**Verify** rapid navigation with a slow decoder. The displayed filename, preview
and controls must always refer to the same draft.

### 5. [x] Implement the crop tool

- Add draggable corners, edges and interior repositioning. Dim the excluded
  area and show a rule-of-thirds grid while adjusting.
- Offer Free, Original, 1:1, 4:5, 3:2 and custom aspect ratios.
- Store the crop edges as fractions of the oriented, rotated image bounds.
  Exclude preview padding, pan and display zoom from saved coordinates.
- Show the resulting pixel dimensions after applying scale and the longest-edge cap.

**Verify** that a crop around an identifiable feature survives window resizing,
zooming, navigation and reopening the draft.

### 6. [x] Combine fine rotation and cropping

- Apply EXIF orientation once. Keep quarter turns, horizontal and vertical
  flips, and the fine angle as separate reversible settings.
- Add **↶ 90°**, **↷ 90°**, a straighten slider from −15° to +15°, numeric
  entry and **Reset angle**. Use positive angles for clockwise rotation.
  Arrow keys adjust by 0.1° and Shift + arrow by 0.01° when the angle control has focus.
- Keep the crop frame stationary while the image rotates underneath. With
  **Auto-crop** enabled, zoom just enough to avoid exposed corners while
  preserving the aspect ratio and crop center where possible.
- With auto-crop off, show exposed areas and let the user reposition or
  shrink the crop. Disable submission until all four corners map inside
  the source. Account for the interpolation footprint at the boundary.
- Add a straighten-by-line tool. A line drawn along a horizon or doorframe
  snaps to the nearer horizontal or vertical axis. Show the proposed angle
  before applying it.
- Recompute from the original geometry on every change. Combine orientation,
  rotation, flips and crop into one inverse mapping for the final render.
  Use an exact pixel path for aligned crops and quarter turns, and high-quality
  interpolation for fractional rotation. Do not call the file-modifying
  rotation handler in [detail.rs](maple-ui/src/detail.rs).

**Verify** with an asymmetric photo containing labeled corners and a grid.
Test +5°, −5°, 0° and a 90° turn followed by +5°. Check portrait and landscape
EXIF orientations, fixed aspect ratios, off-center crops and reset. The final
image must match the preview framing without empty corners or cumulative crop loss.

### 7. [x] Add live photo adjustments

- Start with temperature, brightness and contrast. Add saturation, shadows
  and highlights after the first three match between preview and export.
- Give each slider a neutral value, numeric readout and individual reset.
- Share the adjustment formulas, color space and operation order across
  preview and full-resolution rendering. Keep manual contrast independent
  of the existing CLAHE local contrast setting.

**Verify** that neutral sliders preserve pixels and that changing one photo's
settings leaves the next draft unchanged.

### 8. [x] Add enhancement settings to the same view

| Control | Behavior |
| --- | --- |
| Restoration | Denoise strength, JPEG repair and automatic tone |
| Super-resolution | Off, Real-ESRGAN, SeedVR2 or Kandinsky ImageSR 2.0 |
| Size | 1×, 2×, 4× and longest-edge cap |
| SR strength | Blend from 0% to 100% |
| Kandinsky | Creativity 0–8, default 3. Guard default 6 output pixels |
| SeedVR2 | Scale-dependent guard using the existing backend default |
| Advanced | Adaptive processing and optional face restoration |

- Show only controls relevant to the selected backend. Explain that 1× can
  still run generative enhancement. **Off** bypasses SR. A guard of 0 disables
  the frequency blend.
- Add **Apply settings to remaining…** for color and enhancement settings.
  Keep each photo's framing and leave submitted jobs untouched.

**Verify** that explicit zero values survive saving and reopening. Switching
models must preserve each model's settings without applying them to another model.

## Phase 3 — Queue and ordinary export

### 9. [x] Wire interactive and automatic submission

- **Export & Next** validates the draft, commits a job and advances once the
  queue accepts it. On failure, keep the draft open and explain the issue.
- **Export & Finish** submits the last photo and opens the queue summary.
  **Skip** advances without creating a job. **Back** restores the prior draft.
- Automatic mode submits the same job type with the shared settings.
- Prevent double-click submissions. Offer **Replace queued export** for pending
  jobs and **Export new version** for running or completed jobs.

**Verify** with a slow mock worker. Queue three different crops while the first
job runs. Check that the editor stays responsive and each job retains its settings.

### 10. [x] Render and save ordinary exports

1. Resolve the original source and recheck its hash. For paired files, default
   to the displayed file. Report unsupported RAW sources explicitly. Preserve
   Maple's memory-only handling of remote originals.
2. Decode with color management and apply the geometry from step 6.
3. Apply the manual adjustments and requested output size.
4. Encode with the chosen quality, transparency and metadata policy. Normalize
   orientation and update pixel dimensions.
5. Write a temporary file in the destination directory and publish it atomically
   without overwriting an existing file. Clean up failed writes.

**Verify** each format without Python installed. Compare source hashes before
and after export. Check dimensions, orientation, color profile, GPS removal,
transparency and name collisions.

### 11. [x] Add queue controls and recovery

- Show queued, running, saved, failed, skipped and cancelled items in the
  filmstrip and queue view. Report the active stage and completed count.
- Pause dispatch, resume, cancel pending items, retry failures and open the
  destination folder. Preserve completed files.
- Keep submitted jobs running when the editor closes while Maple remains open.
  Persist jobs and drafts locally. On restart, reconcile interrupted jobs
  with published outputs before offering retry.

**Verify** closing the editor mid-export, restarting Maple during a write,
removing a source and filling the destination. One failure must allow other
jobs to continue.

## Phase 4 — AI integration

### 12. [x] Connect a persistent local enhancement worker

- Extract a callable rendering entry point from
  [enhance.py](scripts/enhance/enhance.py) and reuse the
  [SR backends](scripts/enhance/sr_backends.py).
- Send versioned requests with job IDs, source references or in-memory data,
  geometry, adjustments, enhancement options and output settings. Return
  stage events and a terminal success or failure. Keep logs separate.
- Start with one GPU job at a time. Reuse models across consecutive photos,
  release unused weights when switching backends and keep preview work independent.
- Assign each operation to one renderer. Apply geometry once, then restoration,
  automatic tone, manual adjustments, SR, frequency guard, adaptive or fixed
  blend, optional face restoration and final encoding.

**Verify** that no SR starts before submission. Run a mixed batch containing
plain export, Kandinsky at creativity 3 and guard 6, SeedVR2 and Real-ESRGAN.
Simulate worker failure and verify recovery without duplicate output.

### 13. [x] Run end-to-end acceptance tests

- [x] Interactive export of a +5° crop with manual adjustments matches the preview.
- [x] Automatic export processes every eligible member once in snapshot order.
- [x] Both modes produce matching pixels for identical settings and inputs.
- [x] Editing the next image stays responsive during a full-resolution GPU job.
- [x] Save, close, reopen, retry and cancellation preserve completed work.
- [x] Original files, hashes and library metadata remain unchanged.
- [x] Document setup, supported formats, model installation and recovery in Maple's user guide.
