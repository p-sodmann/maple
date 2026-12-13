# Local super-resolution

From `scripts/enhance`, install the optional [Kandinsky ImageSR 2.0 runtime](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) alongside the existing photo tools.

```sh
uv sync --locked --extra all --extra kandinsky
./setup_seedvr2.sh  # only on a fresh checkout without SeedVR2
```

The first Kandinsky run fetches about 8 GB of model files into
`models/Kandinsky-ImageSR-2.0` under the selected `--model-dir`. Once installed,
run the following commands offline with `.venv/bin/python`. Inputs remain local.

```sh
.venv/bin/python enhance.py photo.HEIC --backend realesrgan
.venv/bin/python enhance.py photo.HEIC --backend seedvr2 --adaptive
.venv/bin/python enhance.py photo.HEIC --backend kandinsky --adaptive --save-stages
.venv/bin/python enhance.py photo.HEIC --backend kandinsky --guard 0 --kandinsky-creativity 2
```

- With no backend specified, the default is Real-ESRGAN. The original shortcuts
  `--mode fast` and `--mode gen` select Real-ESRGAN and SeedVR2 respectively.
- Both generative backends take broad structure from the Real-ESRGAN baseline
  by default. `--guard 0` skips that baseline. For direct SR model comparisons
  keep `--sr-strength 1` and omit `--adaptive`. The models can invent detail.
- Kandinsky uses the local Diffusers pipeline in BF16 on CUDA. It reuses the loaded
  model across files. The model handles its own 1024-pixel output tiles. The
  separate `--tile` setting controls Spandrel models. Start with BF16 on 16 GB
  cards, as FP32 can exceed their memory.
- Kandinsky runs at 1× for native-resolution enhancement, 2× for enlargements
  up to 2× and 4× for larger requests. The final resize honors `--max-side`.
  Requests beyond 4× use interpolation for the remaining enlargement.
  `--kandinsky-creativity` accepts 0 through 8. The Kandinsky defaults are creativity 3
  and a 6 px guard at every scale. Both flags accept explicit overrides.
- `--save-stages` saves the raw generative output at the requested dimensions
  before the guard, SR strength, adaptive blend and optional face restoration.
  `--sr-strength 0` bypasses all SR models.

## Reproduce the comparison

```sh
.venv/bin/python validate_adaptive.py --device cuda photo1.HEIC photo2.HEIC
# Use the directory printed by the previous command.
.venv/bin/python benchmark_backends.py enhanced/validation_EXAMPLE --device cuda
.venv/bin/python -m unittest test_enhance test_validate_adaptive test_backends
```

Open `backends/index.html` in the validation directory. Keep it alongside
`inputs/`, `reference/` and the generated model directories. The runner
also writes `scores.csv`, logs and elapsed time per backend. To run models
separately, use `--backends realesrgan seedvr2` and then `--backends kandinsky`.
Use a fresh output directory with `-o` for repeated comparisons.

The controlled test uses 2× enlargement after adding noise to downsampled
reference crops. Model outputs share SCUNet at 0.8, no tone adjustment, no
guard and no adaptive blend. The end-to-end times include disk I/O, restoration,
model initialization and SeedVR2's per-image subprocess. PSNR measures pixel
similarity to each reference, including its original noise.

## Kandinsky 2× tuning

For the three September photos, this alternative scored highest on mean photo PSNR.

```sh
.venv/bin/python enhance.py photo.HEIC --backend kandinsky --scale 2 --kandinsky-creativity 0 --guard 3
```

Creativity 0 is the lowest model timestep for this scale. It still runs the
generative model. The earlier 2× comparison used creativity 4 and a 3 px guard.
The guard replaces low frequencies with the Real-ESRGAN baseline. A smaller
positive sigma replaces more of Kandinsky's output. Zero disables replacement
entirely and skips the baseline model. Try `--guard 0` for repeating patterns
or when the guard changes soft boundaries too much.

To repeat the experiment on a validation directory, run the following command.

```sh
.venv/bin/python tune_kandinsky.py enhanced/validation_EXAMPLE --previews
```

The runner writes a fresh directory with an interactive `index.html`,
`scores.csv` and optional native photo previews. Each validation input runs
once per creativity level. All five guard values reuse the same floating-point
model predictions. The benchmark uses SCUNet at 0.8, full SR strength, no
tone correction, no adaptive blending and a 2× target. PSNR uses RGB, and
SSIM uses grayscale luminance with an 11×11 Gaussian window. The preview
uses standard tone correction on native crops to show the normal CLI result.
These tests do not establish the best settings for 1×, 4× or adaptive mode.
