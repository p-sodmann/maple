# Exporting a collection

Maple can export a collection as new image files: cropped, straightened,
colour-adjusted and, if you want, restored and upscaled by local AI models.
Exporting never changes your originals or your library. Every export is a new
file in a folder you choose.

## Starting an export

1. Open a collection from **Collections**.
2. Click **Export collection…** in the library header.
3. Choose **what to export**. The choices are:
   - **Whole collection**: every photo in the collection. Stacks are expanded, so each burst frame counts.
   - **Visible photos**: only appears while **Hide Remote** is on.
   - **Selected photos**: only appears while you have photos selected.
4. Choose a **mode**:
   - **Interactive** opens each photo in the review window, where you frame and
     adjust it before it is exported.
   - **Automatic** exports every photo with the same settings and no framing.
5. Choose the **destination** folder. It cannot be inside your library folder,
   because Maple would then import its own exports.
6. Set the **file name** pattern. You can use these placeholders:

   | Placeholder | Becomes |
   |---|---|
   | `{name}` | the original file name without its extension |
   | `{collection}` | the collection's name |
   | `{index}` | the photo's position in the export |
   | `{date}` | the photo's capture date |

   If a name is already taken, Maple adds `-2`, `-3` and so on. It never
   overwrites an existing file.
7. Choose the format and metadata, and optionally an enhancement (see below).

The **Checks** box lists anything that will be left out or that stops the
export. Examples: a missing original, a RAW-only photo, a photo held on another
device, or a destination you cannot write to. A photo that cannot be exported
is left out without stopping the rest.

## The review window

The window shows one photo at a time. On the left is the photo with a toolbar
above it, with the filmstrip underneath. The settings are on the right.

The preview is an **editing preview**. It shows framing and colour adjustments
exactly, but it never runs an AI model. Enhancement runs only after you export
the photo.

### Framing

- **↶ 90° / ↷ 90°** turn the photo. **⇆ / ⇅** mirror it.
- **Straighten** tilts the photo by up to 15° either way. Positive values turn
  it clockwise. You can drag the slider, type a value, or click the slider and
  use the arrow keys (0.1° per press, or 0.01° with Shift).
- **Straighten by line** lets you draw a line along a horizon or a door frame.
  Maple shows the angle that would level the line, and you choose **Apply** or
  **Cancel**.
- **Auto-crop rotated corners** (on by default) enlarges the crop just enough
  that a tilted photo shows no empty corners. If you turn it off, Maple shows
  the empty areas, and you cannot export until the crop is back inside the
  photo.
- **Crop**: drag a corner or edge to resize the crop, or drag inside it to
  move it.
- **Aspect ratio**: choose **Free**, **1:1**, **4:5**, **3:2**, **Original**
  or **Custom**. A ratio follows the shape of your current crop, so 4:5 on a
  landscape crop starts as 5:4. **⇄ Swap** switches between portrait and
  landscape.
- **Fit** shows the whole photo. **100%** shows one image pixel per screen
  pixel; drag to pan.
- **Hold for original** shows the photo without colour adjustments, in the
  same framing, for as long as you hold the button.

### Adjustments

**Auto** asks a small neural network (AdaInt) how this photo should look and
applies its answer as a colour and tone correction, at once and in the
preview. An **Auto** slider then sets how much of it to use (100% is the
network's full suggestion); click **Auto** again, or drag the slider to 0, to
turn it off. The network looks at the whole photo, so cropping or zooming
never changes its suggestion, and the export uses exactly the correction you
saw. It was trained on professional edits of camera raw photos, so on photos
a phone has already processed it can push contrast and colour further than
you want. That is what the slider is for. It adds a fraction of a second
per photo and does not need the AI enhancement tools.

The first click on **Auto** downloads its model (2.5 MB, once) into Maple's
settings folder; Auto switches on when it arrives. This needs Python 3 and a
network connection. To download it ahead of time, or on a machine where the
automatic download fails, run `python3 scripts/adaint/fetch_model.py`. An
export that uses Auto fails with a clear message if the model has since been
removed, rather than exporting without the correction you approved.

The sliders are **Temperature**, **Brightness**, **Contrast**, **Saturation**,
**Shadows** and **Highlights**. They apply on top of Auto, so you can correct
its suggestion. Each one has a ↺ button that resets it alone,
and double-clicking a slider also resets it. When every slider is at its
neutral value and Auto is off, the colours are not changed at all.

### Enhancement

| Control | What it does |
|---|---|
| **Denoise** | removes sensor noise (SCUNet). 0 turns it off |
| **Model** | **Off**, **Real-ESRGAN**, **SeedVR2** or **Kandinsky** super-resolution |
| **Scale**, **Longest edge** | output size, relative to the crop; the longest edge caps it |
| **SR strength** | blends the upscaled result with a plain resize (0–100%) |
| **Creativity** (Kandinsky) | how much new detail the model may invent (0–8, default 3) |
| **Guard** (Kandinsky, SeedVR2) | keeps the original's broad shapes and colours and takes only fine detail from the model, in output pixels. 0 turns the guard off |
| **Adaptive** | varies denoising and upscaling according to how much detail each area has |
| **Advanced** | JPEG repair (Auto repairs JPEG sources only), face restoration |

Kandinsky and SeedVR2 are *generative*: they invent plausible detail, and they
still run at 1×. Use them for holiday photos, not for reading a number plate.
Each model keeps its own settings, so switching models and back loses nothing.

**Apply to remaining…** copies this photo's colour, enhancement and size
settings to every photo you have not reviewed or exported yet. Auto is copied
as an amount: each photo gets its own correction, not this photo's. It never copies
framing, and it never changes exports that are already queued.

### Moving through the photos

| Action | Button | Key |
|---|---|---|
| Export this photo and open the next | **Export & Next →** | |
| Next without exporting | **Skip** | Page Down |
| Previous photo | **Back** | Page Up |
| Undo this photo's edits | **Reset** | |
| Save drafts and close | **Save & close** | Esc |

A photo that is already queued offers **Replace queued export**, which replaces
the queued export with your new settings. A photo that is already exporting or
exported offers **Export new version**, which keeps the earlier file and adds
another one.

### Checking an export against the original

Once a photo's export is saved, **Compare export** (or **V**) shows the
exported file in place of the editing preview. Press **Space** to switch
between the export and the original, and press Space again to switch back.

The original is shown with the same framing as the export (rotation, flips,
straightening and crop) and at the same pixel size, but without colour
adjustments or enhancement. Nothing moves when you switch, so whatever changes
on screen was done by the adjustments, restoration or upscaling.

| Action | Mouse | Key |
|---|---|---|
| Switch between export and original | **Showing export / original** button | Space |
| Zoom in or out at the pointer | scroll wheel | + / − |
| Whole picture | **Fit** | 0 |
| One export pixel per screen pixel | **100%** | 1 |
| Move around | drag | |
| Back to editing | **Back to editing** | Esc |

Zoom and position stay the same when you switch, so you can zoom in on one
detail and flip between the two versions. If the exported file has been moved
or deleted, the view says so.

### Edits carry over to the next export

Maple remembers each photo's framing (rotation, flips, straightening, crop and
aspect) and colour adjustments. The next time you export a collection that
contains the same photo, it opens with those edits instead of starting from
scratch. This works for any collection the photo is in.

- **Enhancement and output size are not carried over.** They come from what
  you choose in the setup window for this export.
- A photo counts as edited once you have looked at it in the review window or
  exported it. **Reset** makes Maple forget the photo's edits.
- Edits belong to the exact file. If a photo is rotated in Maple, its file
  changes and it starts fresh.
- **Automatic** exports neither use nor change remembered edits.

The edits are stored in `exports/looks.json` in Maple's settings folder.

## The queue

Photos are exported one at a time, in the background. Each filmstrip thumbnail
carries a badge: queued, running, saved, failed, skipped or edited. The queue
panel can **Pause** and **Resume** the queue, **Retry failed** exports,
**Cancel pending** exports and **Open folder**. The header always shows what
the queue is doing, as in "4 saved · 1 running · 1 queued". Click it to reopen
the window.

- **Closing the window** does not stop exports. They carry on while Maple is
  open.
- **Quitting or a crash** loses nothing. Drafts and the queue are saved under
  Maple's settings folder (`exports/`). On the next start, Maple checks any
  export that was running:
  - if its file was finished, it is marked saved;
  - otherwise it is marked failed, and **Retry failed** runs it again.

  Half-written files never appear under their final name. Maple writes to a
  hidden temporary file first and removes leftovers on start.
- **A failed export** stops only that photo. Its badge and the queue panel
  give the reason, for example a missing source, a full disk or a model that
  stopped.

## Formats and metadata

| Format | Colour depth | Transparency | Colour profile | Camera metadata (EXIF) |
|---|---|---|---|---|
| JPEG | 8-bit | flattened onto white | kept | kept |
| PNG | 8-bit, or 16-bit when the source has more than 8 bits | kept | kept | kept |
| WebP (lossy) | 8-bit | kept | kept | kept |
| TIFF | 16-bit | kept | kept | **not written** |

- **Quality** applies to JPEG and WebP.
- **Orientation** is applied to the pixels, so the file always says "upright",
  and the stored pixel dimensions match the new size.
- **Remove location (GPS)** is on by default.
- **Keep camera metadata** keeps the date, camera and exposure details.
- If you need EXIF in a lossless file, choose PNG, because TIFF exports carry no
  EXIF.

These photos cannot be exported:

- **RAW-only photos.** Maple cannot decode RAW files for export, so it uses the
  JPEG of a RAW + JPEG pair.
- **Photos held on another device**, unless a sync relay to that device is
  connected. The original is then fetched into memory only.

## Installing the enhancement models

Plain exports need nothing extra. Enhancement uses Maple's Python tools, and
a CUDA GPU is strongly recommended. Installing needs
[uv](https://docs.astral.sh/uv/) and several GB of disk for the Python
environment.

**From the macOS app.** `Maple.app` carries the tools but cannot run them from
inside the app itself. Run its installer once in Terminal:

```sh
"/Applications/Maple.app/Contents/Resources/enhance/install.sh"
```

It copies the tools to `~/Library/Application Support/maple/enhance` and sets
up their environment there. Maple finds them on its own, and an open export
window notices them without a restart. Run the installer again after updating
Maple to update the tools too; downloaded models are kept. The export window
shows the same command when an export needs the tools and they are missing.

**From a source checkout.**

```sh
cd scripts/enhance
./install.sh             # or: uv sync --locked --extra all --extra kandinsky
./install.sh --seedvr2   # also set up SeedVR2
```

In a checkout the installer leaves the tools where they are.

- **Small models** download automatically into the tools' `models` folder the
  first time they are needed. This covers SCUNet, FBCNN, Real-ESRGAN, GFPGAN
  and CodeFormer.
- **Kandinsky ImageSR 2.0** is about 8 GB. The **Checks** box says when an
  export will download it. While it downloads, the review window shows
  "Exporting (downloading …)" for that photo.
- **SeedVR2** needs its own folder, created by `install.sh --seedvr2` (or
  `setup_seedvr2.sh`). It needs CUDA, so the installer skips it on macOS. If
  it is missing, the Checks box says so and the export cannot start.

Maple looks for the tools in this order:

1. the folder named by the environment variable `MAPLE_ENHANCE_DIR`;
2. the `scripts/enhance` folder of the source checkout Maple was built from;
3. an `enhance` folder next to the Maple program;
4. `enhance` in Maple's settings folder, which is where `install.sh` puts
   them (`~/Library/Application Support/maple/enhance` on macOS,
   `~/.config/maple/enhance` on Linux).

Maple starts one enhancement process when the first photo needs it, and keeps
it running so that the models load only once. If the process stops, the photo
it was working on fails, the next photo starts a fresh process, and **Retry
failed** finishes the failed one. Its output goes to `exports/enhance-worker.log`
in Maple's settings folder. Check that log first when an enhanced export fails.

**A stuck process is stopped.** The process reports what it is doing: each
stage, each SeedVR2 tile as it finishes, and a sign of life every few seconds
while it downloads. If it reports nothing for 30 minutes, Maple stops it,
along with anything it started, and the photo fails with "stopped
responding". A process that takes longer than 5 minutes to start is given up
on the same way. Long runs are not cut short as long as they keep reporting.
If a slow machine needs longer than 30 minutes for one step, start Maple with
`MAPLE_ENHANCE_TIMEOUT_SECS` set to a larger number of seconds.
