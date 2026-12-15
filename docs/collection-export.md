# Collection export in Maple

Design proposal for the desktop app. The examples below use illustrative counts.

## Start from a collection

Place **Export collection…** in the Library toolbar when a collection is active.
Show the collection name and exact count in the modal. Take a snapshot of the
collection members in display order at the start of the session. Use the full
collection query, including all member images in collapsed stacks. If a filter
or selection narrows the view, make the scope explicit before starting.

| Interactive | Automatic |
| --- | --- |
| Review crop, rotation, adjustments and enhancement for each image. | Apply one configuration to all images and keep the original framing. |
| **Review 42 photos** opens the editor. | **Export 42 photos** submits the batch. |

Both modes share a destination picker, format, quality where applicable,
naming, metadata options and initial enhancement settings. Show the proposed
output path and resolve name collisions without overwriting existing files.
Preflight the destination, selected backend and source availability. Report
unavailable images separately and let the user proceed with accessible ones.
Offer a plain export even when AI dependencies are missing.

## Interactive workspace

Use a resizable Slint window after the setup modal. Keep every per-photo
control on the same screen. The preview gets most of the available space.

```text
 Autumn walk      07 / 42      IMG_2074.HEIC           4 saved · 1 running · 1 queued
 ┌───────────────────────────────────────────────┐  Framing
 │  Fit     100%     Hold for original           │  ↶ 90°   ↷ 90°   Straighten 0°
 │                                               │  Free   Original   1:1   4:5   3:2
 │        ┌────────────────────────────┐         │
 │        │            │               │         │  Adjustments                Reset
 │        │   Drag to frame the crop   │         │  Temperature       ───●───   0
 │        │────────────┼───────────────│         │  Brightness        ───●───   0
 │        │            │               │         │  Contrast          ───●───   0
 │        └────────────────────────────┘         │
 │                                               │  Enhancement
 │  Editing preview · AI pending                 │  Denoise           ─────●─  80%
 └───────────────────────────────────────────────┘  Super-resolution  Kandinsky   2×
                                                    SR strength       ──────● 100%
 [✓] [✓] [✓] [✓] [↻] […] [07] [08] [09] [10]      Creativity 3   Guard 6 px
                                                    Adaptive □   Advanced ▸
 Output   6048 × 8064 px   ·   JPEG 95              Apply settings to remaining…
 [Back]     [Skip]                   [Save & close]               [Export & Next →]
```

- Changes to framing and basic adjustments update a downscaled preview immediately.
  Holding Original keeps the same framing so the comparison stays aligned.
  Clearly distinguish this preview from the final AI render.
- Display the actual planned output dimensions after rotation, crop, scale and
  longest-edge cap. Offer Off, Real-ESRGAN, SeedVR2 and Kandinsky. An explicit
  Off switch avoids confusing native-scale generative enhancement with simple resizing.
- Show relevant model settings inline. For Kandinsky start at creativity 3 and
  guard 6 px. Keep JPEG repair and face restoration under Advanced.
  Automatic tone is an adjustment, not an enhancement: an **Auto** button in
  Adjustments (AdaInt, run in Maple and previewed live). Keep basic contrast separate from local contrast enhancement.
- **Export & Next** validates and freezes the current settings, adds the photo to
  the queue, then advances immediately. The last button reads **Export & Finish**.
  **Skip** submits nothing. Back and filmstrip navigation restore each draft.
  Applying settings to remaining photos excludes crop and rotation by default
  and leaves submitted photos alone.
- Revisiting a submitted photo shows its status and saved settings. A changed
  photo requires an explicit **Replace queued export** or **Export new version**.
  Navigating past it again cannot silently create duplicates. Editing a running
  job creates a draft separate from that job.
- Closing the editor leaves submitted work running while Maple is open.
  A queue indicator reopens the session. On completion show saved, skipped and
  failed counts, **Retry failed** and **Open folder**. Pause stops dispatch,
  cancellation stops pending items, and completed files stay intact.

## Rendering and execution

1. Resolve the original source through Maple's locality handling. For paired
   images default to the displayed file. Do not silently substitute thumbnails
   or embedded RAW previews. Preserve the remote relay's memory-only source policy.
2. Bake in EXIF orientation once, apply quarter turns and straightening, then
   crop in the rotated coordinate system. Store crop edges as fractions of that
   frame. Keep the crop within valid image bounds after straightening.
3. Apply selected restoration, then automatic tone (the photo's AdaInt LUT,
   predicted from the whole oriented photo), then manual temperature,
   brightness and contrast, then optional SR, guard, adaptive blend and faces.
   Share the adjustment formulas, automatic tone included, between preview
   and export. The preview omits the Python models; AdaInt is small enough to
   run in Maple. Write correct orientation,
   dimensions and colour metadata, honoring the chosen privacy options.
4. Save to a temporary output and publish atomically. Never modify a source
   photo or its library record during export.

Maple owns the session, drafts, output reservations, progress and retries.
Store an immutable per-job copy of the source ID and hash, edits, backend,
output settings and destination. Recheck source identity before rendering.
Persist session state locally so an interrupted job can be retried after restart.
Queue records contain settings and references, never full image buffers.

Use one background GPU job at a time initially. A persistent local Python
worker can reuse models across images. Define a versioned request and event
format with job IDs, stage progress, terminal success or failure, and a
separate diagnostic log. Keep preview decoding independent of the GPU queue.
When switching models, release unused GPU weights before loading the next one.
Keep plain export available through Maple without Python.

## Maple integration points

- `maple-ui/src/collections_page.rs` opens collections in the Library.
  `maple-ui/ui/app.slint` exposes the active collection ID. Fetch ordered
  records, not the 12-image collection preview or the membership set.
- `maple-ui/src/image_loader.rs` shows the local and remote loading paths.
  The detail window's rotation in `maple-ui/src/detail.rs` modifies the file.
  Export rotation must be a view transform.
- `scripts/enhance/enhance.py` already handles restoration, SR, per-file failures
  and output encoding. Extract a callable render function for the worker. Its
  existing `--contrast` controls CLAHE mixing, so manual contrast needs its own
  operation.

## First implementation slice

Build collection snapshot, setup modal, interactive review and automatic
submission on a shared queue. Verify ordinary exports first with an asymmetric
EXIF-rotated photo, a repeated filename, an unavailable source and a slow
mock worker. Test that Next stays responsive, crop coordinates match at full
resolution, settings cannot leak across jobs, and source hashes stay unchanged.
Then connect the persistent enhancement worker and verify a mixed batch with
Kandinsky, plain export, a failed job and a retry.
