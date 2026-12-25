#!/usr/bin/env python3
"""Fetch the AdaInt model behind Maple's "Auto" adjustment.

    python3 fetch_model.py                     # into Maple's config dir
    python3 fetch_model.py --out <file.bin>    # somewhere else
    python3 fetch_model.py --from <ckpt.pth>   # convert a checkpoint you already have

Maple runs this itself the first time Auto is clicked; running it by hand does
the same. **Standard library only** - no torch, no numpy, no venv - so it works
on any machine that can build Maple.

What it does:
 1. downloads AdaInt's released FiveK-sRGB checkpoint (Yang et al., CVPR 2022,
    https://github.com/imcharlesy/AdaInt, Apache-2.0) from a URL pinned to one
    commit, and refuses it unless its SHA-256 is the pinned one;
 2. reads it **without unpickling arbitrary code**: a .pth file is a zip holding
    a pickle, and pickle can run anything. The unpickler here resolves exactly
    the handful of names a tensor state dict needs and refuses every other;
 3. writes the tensors in the flat little-endian format `maple_export::adaint`
    reads (magic `MAPLEADAINT1`, then per tensor: ndim, dims, float32 data),
    atomically, so a half-written model is never seen.

The weights were trained on the MIT-Adobe FiveK dataset, whose own terms are
for research use; Maple downloads them on the user's machine at the user's
request rather than redistributing them.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import pickle
import struct
import sys
import tempfile
import urllib.request
import zipfile
from array import array
from pathlib import Path

COMMIT = "5678851339dff90becb09c3dec41e7214207ccbc"
URL = f"https://github.com/ImCharlesY/AdaInt/raw/{COMMIT}/pretrained/AiLUT-FiveK-sRGB.pth"
SHA256 = "bca51f280f148b1edaa71a863e6f57a78668162e2cc35fcd93b5a8c1ed81eacf"
FILE = "adaint-fivek-srgb.bin"
MAGIC = b"MAPLEADAINT1"

# Checkpoint key -> the order and shapes Maple reads.
ORDER = (
    [(f"backbone.{i}.0.{p}") for i in range(5) for p in ("weight", "bias")]
    + [f"backbone.{i}.2.{p}" for i in range(4) for p in ("weight", "bias")]
    + ["lut_generator.weights_generator.weight", "lut_generator.weights_generator.bias",
       "lut_generator.basis_luts_bank.weight",
       "adaint.intervals_generator.weight", "adaint.intervals_generator.bias"]
)


def default_out() -> Path:
    """Maple's `config_dir()/models` (directories::ProjectDirs("", "", "maple"))."""
    home = Path.home()
    if sys.platform == "darwin":
        base = home / "Library" / "Application Support" / "maple"
    elif os.name == "nt":
        base = Path(os.environ.get("APPDATA", home / "AppData" / "Roaming")) / "maple" / "config"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / "maple"
    return base / "models" / FILE


# ── reading a .pth without torch ─────────────────────────────────────

class Tensor:
    def __init__(self, data: array, shape: tuple):
        self.data, self.shape = data, shape


def _rebuild_tensor(storage, offset, size, stride, *_rest):
    shape = tuple(size)
    n = 1
    for s in shape:
        n *= s
    contiguous, acc = [], 1
    for s in reversed(shape):
        contiguous.insert(0, acc)
        acc *= s
    if tuple(stride) == tuple(contiguous) or n == 0:
        return Tensor(storage[offset:offset + n], shape)
    out = array("f", bytes(4 * n))  # strided: gather element by element
    idx = [0] * len(shape)
    for i in range(n):
        out[i] = storage[offset + sum(a * b for a, b in zip(idx, stride))]
        for d in reversed(range(len(shape))):
            idx[d] += 1
            if idx[d] < shape[d]:
                break
            idx[d] = 0
    return Tensor(out, shape)


class _FloatStorage:
    """Marker for the storage type named in a persistent id."""


class SafeUnpickler(pickle.Unpickler):
    ALLOWED = {
        ("collections", "OrderedDict"): __import__("collections").OrderedDict,
        ("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor,
        ("torch", "FloatStorage"): _FloatStorage,
    }

    def __init__(self, data: bytes, storages):
        super().__init__(io.BytesIO(data))
        self.storages = storages

    def find_class(self, module, name):
        try:
            return self.ALLOWED[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError(f"refusing {module}.{name}: not part of a float state dict") from None

    def persistent_load(self, pid):
        kind, stype, key, _location, _numel = pid
        if kind != "storage" or stype is not _FloatStorage:
            raise pickle.UnpicklingError(f"unsupported storage {pid!r}")
        return self.storages(key)


def read_checkpoint(raw: bytes) -> dict:
    z = zipfile.ZipFile(io.BytesIO(raw))
    pkl = next(n for n in z.namelist() if n.endswith("/data.pkl"))
    root = pkl[: -len("data.pkl")]

    def storage(key):
        a = array("f")
        a.frombytes(z.read(f"{root}data/{key}"))
        if sys.byteorder != "little":
            a.byteswap()
        return a

    obj = SafeUnpickler(z.read(pkl), storage).load()
    return obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj


def convert(raw: bytes) -> bytes:
    sd = read_checkpoint(raw)
    out = io.BytesIO()
    out.write(MAGIC)
    out.write(struct.pack("<I", len(ORDER)))
    for k in ORDER:
        t = sd[k]
        out.write(struct.pack("<I", len(t.shape)))
        out.write(struct.pack(f"<{len(t.shape)}I", *t.shape))
        a = array("f", t.data)
        if sys.byteorder != "little":
            a.byteswap()
        out.write(a.tobytes())
    return out.getvalue()


# ── main ─────────────────────────────────────────────────────────────

def download() -> bytes:
    print(f"downloading {URL}", file=sys.stderr, flush=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "maple-fetch-model"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=None, help=f"output file (default: {default_out()})")
    ap.add_argument("--from", dest="src", type=Path, help="convert this checkpoint instead of downloading")
    args = ap.parse_args(argv)
    out = args.out or default_out()

    raw = args.src.read_bytes() if args.src else download()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256:
        print(f"error: checkpoint SHA-256 is {digest}, expected {SHA256}; refusing it", file=sys.stderr)
        return 1
    model = convert(raw)

    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".adaint-", dir=out.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(model)
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    print(f"wrote {out} ({len(model)} bytes)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
