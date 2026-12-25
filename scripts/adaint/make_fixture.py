"""Write the parity fixture the Rust port of AdaInt is tested against.

    scripts/enhance/.venv/bin/python -I make_fixture.py <AiLUT-FiveK-sRGB.pth> maple-export/tests/fixtures

Needs torch (the enhance venv has it): the fixture is the PyTorch reference's
answer (`adaint_ref.py`). The model Maple itself runs is written by
`fetch_model.py`, which needs only the standard library.

The fixture (`adaint-fixture.bin`) is a deterministic synthetic 97x61 image, the
reference 256x256 analysis input and LUT (every SAMPLE-th value), the vertices,
and ailut_apply's output on the image - the Rust tests reproduce each stage
against it.
"""

import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaint_ref import AdaIntFiveK, analysis_input, ailut_apply  # noqa: E402

SAMPLE = 101


def put(f, arr: np.ndarray):
    arr = np.ascontiguousarray(arr, dtype="<f4")
    f.write(struct.pack("<I", arr.ndim))
    f.write(struct.pack(f"<{arr.ndim}I", *arr.shape))
    f.write(arr.tobytes())


def main(ckpt: str, out_dir: str):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = AdaIntFiveK.load(ckpt)
    # Fixture: a smooth, colourful, non-square image.
    h, w = 61, 97
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.stack([
        0.5 + 0.45 * np.sin(xx / 9.0),
        0.3 + 0.3 * (yy / h),
        0.5 + 0.4 * np.cos((xx + yy) / 13.0),
    ], axis=-1)
    img_u8 = np.clip(np.round(img * 255), 0, 255).astype(np.uint8)
    x = analysis_input(img_u8)
    lut, vert = m(torch.from_numpy(x)[None])
    lut, vert = lut.numpy(), vert.numpy()
    applied = ailut_apply(img_u8.astype(np.float32) / 255.0, lut, vert)
    with open(out / "adaint-fixture.bin", "wb") as f:
        f.write(b"MAPLEADAFIX1")
        # The input and the LUT are stored every SAMPLE-th value of their
        # flattened (C order) form: enough to catch any layout or arithmetic
        # slip, small enough to commit.
        put(f, img_u8.astype(np.float32))
        put(f, x.reshape(-1)[::SAMPLE])
        put(f, lut.reshape(-1)[::SAMPLE])
        put(f, vert)
        put(f, applied)
    print("fixture", (out / "adaint-fixture.bin").stat().st_size, "bytes")
    print("vertices[0][:6]", vert[0][:6])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
