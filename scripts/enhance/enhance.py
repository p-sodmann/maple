#!/usr/bin/env python3
"""
enhance.py — "Zoom. Enhance." For real this time (within the laws of information theory).

AI enhancement pipeline for low-quality phone photos. Local, open-source models only.

    1. JPEG sources only (--jpeg to force)  FBCNN          (non-generative)
    2. Real-world denoise         SCUNet         (non-generative)
    3. Tone / colour              gray-world WB + CLAHE on L*   (classical, no AI)
    4. Upscale
         fast mode:               Real-ESRGAN x4plus (or any spandrel-compatible model)
         gen mode:                SeedVR2 or Kandinsky ImageSR 2.0 + frequency-blend guard
    5. Faces (optional)           GFPGAN v1.4 / CodeFormer, blended back with a strength knob
    6. Fidelity check (optional)  LPIPS between input and output, measures perceptual change

Everything is fixed at native resolution first and upscaled last, because SR
amplifies any noise or JPEG blocking that is still in the image.

-------------------------------------------------------------------------------
Setup with uv (pulls CUDA 13.2 PyTorch wheels; fine for RTX 50-series / Blackwell):

    uv sync --extra all          # or pick: --extra faces --extra heic --extra check
    ./setup_seedvr2.sh           # optional, for SeedVR2 (own venv)
    uv sync --extra kandinsky --extra heic  # optional, for Kandinsky ImageSR 2.0

Models for the fast path download automatically into ./models on first use.
Tagged colours are converted to sRGB for processing and export. PNG/WebP/TIFF
retain transparency. TIFF uses uncompressed 16-bit samples. SeedVR2 still images
use seedvr2_image.py in its own environment for 16-bit PNG interchange.

Examples:
    uv run enhance.py IMG_1234.jpg                         # restore + 2x upscale
    uv run enhance.py photos/ -o out/ --scale 1            # restore only, no upscale
    uv run enhance.py photos/ --faces --face-strength 0.6
    uv run enhance.py IMG.jpg --zoom 0.4,0.3,0.2,0.2 --scale 4   # zoom and enhance
    uv run enhance.py IMG.jpg --adaptive --save-stages     # local strengths and maps
    uv run enhance.py IMG.jpg --mode gen                   # SeedVR2
    uv run --extra kandinsky enhance.py IMG.jpg --backend kandinsky --scale 2

Disclaimer: generative mode INVENTS plausible detail. Nice for holiday photos,
useless for reading the licence plate in the reflection of a sunglass lens.
-------------------------------------------------------------------------------
"""
from __future__ import annotations

import argparse
import glob
import io
import math
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageCms, ImageOps

from sr_backends import Backend, KANDINSKY_MODEL, Kandinsky, RealESRGAN, SeedVR2, resize, upscale

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}

# name -> (url, filename, licence)
MODELS = {
    "fbcnn": (
        "https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth",
        "fbcnn_color.pth",
        "Apache-2.0",
    ),
    "scunet": (
        "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth",
        "scunet_color_real_psnr.pth",
        "Apache-2.0",
    ),
    "scunet-gan": (
        "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_gan.pth",
        "scunet_color_real_gan.pth",
        "Apache-2.0",
    ),
    "realesrgan": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "RealESRGAN_x4plus.pth",
        "BSD-3-Clause",
    ),
    "gfpgan": (
        "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
        "GFPGANv1.4.pth",
        "Apache-2.0",
    ),
    "codeformer": (
        "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
        "codeformer.pth",
        "S-Lab (non-commercial)",
    ),
}


# --------------------------------------------------------------------------- utils
def log(msg: str, quiet: bool = False) -> None:
    if not quiet:
        print(msg, flush=True)


def banner() -> None:
    print(
        "\n  ┌──────────────────────────────────────────┐\n"
        "  │  ENHANCE.  ENHANCE.  ...ENHANCE.         │\n"
        "  │  (local models only; no satellites used) │\n"
        "  └──────────────────────────────────────────┘\n",
        flush=True,
    )


def ensure_model(key: str, model_dir: Path) -> Path:
    url, fname, _lic = MODELS[key]
    path = model_dir / fname
    if path.exists():
        return path
    model_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    print(f"  downloading {fname} ...", flush=True)

    last = [-1]

    def hook(blocks, bs, total):
        if total > 0:
            pct = min(100, blocks * bs * 100 // total)
            if pct != last[0]:
                last[0] = pct
                print(f"\r  {fname}: {pct:3d}%", end="", flush=True)

    urllib.request.urlretrieve(url, tmp, hook)
    print()
    tmp.rename(path)
    return path


def collect_inputs(inputs: list[str]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
        elif p.is_file():
            files.append(p)
        else:
            files += [Path(f) for f in sorted(glob.glob(item)) if Path(f).is_file() and Path(f).suffix.lower() in IMAGE_EXTS]
    return files


@dataclass
class Loaded:
    rgb: np.ndarray  # float32 HWC sRGB in [0,1]
    exif: bytes | None
    icc: bytes | None
    alpha: np.ndarray | None = None


SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
# A TIFF's pixel layout belongs to that file, not to the exported EXIF.
LAYOUT_TAGS = {254, 256, 257, 258, 259, 262, 266, 273, 277, 278, 279, 284, 317,
               320, 322, 323, 324, 325, 330, 338, 339, 513, 514, 529, 530, 531, 532, 34675}


def load_image(path: Path) -> Loaded:
    with Image.open(path) as source:
        png = source.format == "PNG"
        high_depth = (png and source.tile and ";16" in str(source.tile[0][3])) or (
            source.format == "TIFF" and 16 in source.tag_v2.get(258, ())
        )
        im = ImageOps.exif_transpose(source)
        icc = im.info.get("icc_profile")
        ex = im.getexif()
        for tag in LAYOUT_TAGS.intersection(ex):
            del ex[tag]
        if ex:
            ex[274] = 1
        # Pillow normally decodes RGB16 into RGB8. OpenCV preserves the samples.
        high_depth = high_depth and source.mode in ("RGB", "RGBA")
        orientation = source.getexif().get(274, 1)

    alpha = None
    if "A" in im.getbands() or "transparency" in im.info:
        alpha = np.asarray(im.convert("RGBA").getchannel("A"), np.float32) / 255
    if icc:
        profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        if ImageCms.getProfileName(profile).strip().lower() not in ("srgb", "srgb built-in", "srgb iec61966-2.1"):
            # OpenCV Lab and the neural networks both expect sRGB primaries.
            color = im if im.mode in ("CMYK", "L") else im.convert("RGB")
            im = ImageCms.profileToProfile(color, profile, SRGB, outputMode="RGB")
            icc = SRGB.tobytes()
            high_depth = False
            if 34665 in ex:
                ex.get_ifd(34665)[40961] = 1

    arr = None
    if high_depth:
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is not None and raw.dtype == np.uint16 and raw.ndim == 3:
            # OpenCV's TIFF reader already applies orientation, PNG's does not.
            if png:
                raw = orient_array(raw, orientation)
            arr = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB).astype(np.float32) / 65535
            if raw.shape[2] == 4:
                alpha = raw[..., 3].astype(np.float32) / 65535
    if arr is None:
        if im.mode in ("I;16", "I;16B", "I"):
            grey = np.clip(np.asarray(im, np.float32) / 65535, 0, 1)
            arr = np.repeat(grey[..., None], 3, axis=2)
        else:
            arr = np.asarray(im.convert("RGB"), np.float32) / 255
    return Loaded(arr, ex.tobytes() if ex else None, icc, alpha)


def orient_array(raw, orientation):
    if orientation in (5, 6, 7, 8):
        raw = raw.swapaxes(0, 1)
    if orientation in (2, 3, 6, 7):
        raw = raw[:, ::-1]
    if orientation in (3, 4, 7, 8):
        raw = raw[::-1]
    return raw


def save_image(rgb: np.ndarray, path: Path, exif: bytes | None, icc: bytes | None,
               quality: int, alpha: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as f:
        tmp = Path(f.name)
    try:
        _encode_image(rgb, tmp, exif, icc, quality, alpha)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _encode_image(rgb, path, exif, icc, quality, alpha):
    ext = path.suffix.lower()
    h, w = rgb.shape[:2]
    tags = Image.Exif()
    if exif:
        tags.load(exif)
        if 34665 in tags:
            tags.get_ifd(34665).update({40962: w, 40963: h})
    if alpha is not None:
        alpha = resize(alpha, w, h)
        if ext in (".jpg", ".jpeg"):
            rgb = rgb * alpha[..., None] + (1 - alpha[..., None])
            alpha = None
    if ext in (".tif", ".tiff"):
        # Pillow's IFD serializer places the strip after EXIF, GPS and ICC data.
        # Write native 16-bit samples in rows to avoid Pillow's RGB8 conversion.
        channels = 4 if alpha is not None else 3
        tags.update({256: w, 257: h, 258: (16,) * channels, 259: 1, 262: 2, 273: (0,),
                     277: channels, 278: h, 279: (w * h * channels * 2,), 284: 1})
        if alpha is not None:
            tags[338] = (2,)  # unassociated alpha
        if icc:
            tags[34675] = icc
        header = tags.tobytes()[6:]  # omit the JPEG EXIF prefix
        dtype = "<u2" if header.startswith(b"II") else ">u2"
        with path.open("wb") as stream:
            stream.write(header)
            for y in range(0, h, 128):
                rows = rgb[y:y+128]
                if alpha is not None:
                    rows = np.dstack((rows, alpha[y:y+128]))
                np.rint(np.clip(rows, 0, 1) * 65535).astype(dtype).tofile(stream)
        return
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8))
    if alpha is not None:
        im.putalpha(Image.fromarray(np.rint(alpha * 255).astype(np.uint8)))
    kw = {}
    if tags:
        kw["exif"] = tags.tobytes()
    if icc:
        kw["icc_profile"] = icc
    if ext in (".jpg", ".jpeg"):
        im.save(path, quality=quality, subsampling=0, **kw)
    elif ext == ".webp":
        im.save(path, quality=quality, **kw)
    else:
        im.save(path, **kw)


def blend(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """t=0 -> a, t=1 -> b"""
    if t >= 1:
        return b
    if t <= 0:
        return a
    return a * (1 - t) + b * t


def parse_zoom(spec: str, W: int, H: int) -> tuple[int, int, int, int]:
    vals = [float(v) for v in spec.split(",")]
    if len(vals) != 4:
        raise ValueError("--zoom expects x,y,w,h")
    if all(v <= 1.0 for v in vals):  # fractions
        x, y, w, h = vals[0] * W, vals[1] * H, vals[2] * W, vals[3] * H
    else:
        x, y, w, h = vals
    x, y = int(max(0, x)), int(max(0, y))
    w, h = int(min(W - x, w)), int(min(H - y, h))
    if w < 8 or h < 8:
        raise ValueError("--zoom region is too small")
    return x, y, w, h


# --------------------------------------------------------------------------- models
_EXTRA_ARCHES = False


def _install_extra_arches() -> None:
    """Register non-commercial arches (CodeFormer etc.) once, if installed."""
    global _EXTRA_ARCHES
    if _EXTRA_ARCHES:
        return
    _EXTRA_ARCHES = True
    try:
        import spandrel_extra_arches

        spandrel_extra_arches.install()
    except ImportError:
        pass
    except Exception:  # already registered
        pass


def tile_window(start, end, length, margin, scale):
    """Complementary linear weights, including a truncated final tile."""
    left, right = max(0, start - margin), min(length, end + margin)
    weights = np.ones((right - left) * scale, np.float32)
    if margin:
        pos = np.arange(left * scale, right * scale, dtype=np.float32) + 0.5
        width = 2 * margin * scale
        if start:
            weights *= np.clip(0.5 + (pos - start * scale) / width, 0, 1)
        if end < length:
            weights *= np.clip(0.5 + (end * scale - pos) / width, 0, 1)
    return left, right, weights


class Net:
    """A spandrel model with tiled inference."""

    def __init__(self, path: Path, device: torch.device, fp16: bool, tile: int, overlap: int):
        from spandrel import ImageModelDescriptor, ModelLoader

        _install_extra_arches()

        desc = ModelLoader().load_from_file(str(path))
        if not isinstance(desc, ImageModelDescriptor):
            raise SystemExit(f"{path.name}: not a single-image model")
        self.desc = desc
        self.device = device
        self.dtype = torch.float32
        if fp16 and device.type == "cuda":
            if desc.supports_half:
                self.dtype = torch.float16
            elif desc.supports_bfloat16:
                self.dtype = torch.bfloat16
        desc.to(device).eval()
        if self.dtype != torch.float32:
            desc.model.to(self.dtype)
        self.scale = desc.scale
        self.tile = tile
        self.overlap = overlap
        self.name = path.name

    def to_tensor(self, rgb: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(rgb).permute(2, 0, 1)[None].to(self.device, self.dtype)

    @staticmethod
    def to_numpy(t: torch.Tensor) -> np.ndarray:
        return t[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.desc(x)

    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray, *, output_scale: int | None = None) -> np.ndarray:
        while True:
            try:
                return self._infer(rgb, output_scale)
            except torch.cuda.OutOfMemoryError:
                size = max(rgb.shape[:2])
                current = min(size, self.tile or size)
                if self.device.type != "cuda" or current <= 64:
                    raise
                self.tile = max(64, current // 2)
                print(f"{self.name}: CUDA memory exhausted, retrying with tile {self.tile}", file=sys.stderr)
            # Release the failed call's traceback and tensors before retrying.
            torch.cuda.empty_cache()

    def _infer(self, rgb: np.ndarray, output_scale: int | None) -> np.ndarray:
        H, W = rgb.shape[:2]
        s = self.scale
        if self.tile <= 0 or (H <= self.tile and W <= self.tile):
            result = self.to_numpy(self.forward(self.to_tensor(rgb)))
            return resize(result, W * output_scale, H * output_scale) if output_scale else result

        # Keep half the context as padding, crossfade the other half. Reuse
        # the same inference patches so blending adds no model calls.
        # For integer reductions (e.g. 4x -> 2x), area bins align at tile edges.
        d = output_scale or s
        out = np.zeros((H * d, W * d, 3), dtype=np.float32)
        t, o = self.tile, self.overlap
        margin = min(o // 2, t // 2)
        for y0 in range(0, H, t):
            for x0 in range(0, W, t):
                y1, x1 = min(y0 + t, H), min(x0 + t, W)
                py0, px0 = max(0, y0 - o), max(0, x0 - o)
                py1, px1 = min(H, y1 + o), min(W, x1 + o)
                patch = self.to_numpy(self.forward(self.to_tensor(rgb[py0:py1, px0:px1])))
                ya, yb, wy = tile_window(y0, y1, H, margin, d)
                xa, xb, wx = tile_window(x0, x1, W, margin, d)
                centre = patch[(ya-py0)*s:(yb-py0)*s, (xa-px0)*s:(xb-px0)*s]
                centre = resize(centre, (xb-xa)*d, (yb-ya)*d)
                out[ya*d:yb*d, xa*d:xb*d] += centre * (wy[:, None] * wx)[..., None]
        return out


class FBCNNNet(Net):
    """FBCNN with optional fixed JPEG quality (consistent across tiles)."""

    def __init__(self, *a, qf: int | None = None, **kw):
        super().__init__(*a, **kw)
        self.qf = qf

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qf is None:
            return self.desc(x)
        qf_in = torch.tensor([[1.0 - self.qf / 100.0]], device=self.device, dtype=self.dtype)
        return self.desc.model(x, qf_input=qf_in)[0]


# --------------------------------------------------------------------------- classical tone
def auto_tone(rgb: np.ndarray, wb: float, clahe: float, mix: float) -> np.ndarray:
    """Deliberately gentle: phone ISPs already tone-map; we only fix obvious casts
    and lift flat local contrast."""
    out = rgb.astype(np.float32)
    if wb > 0:
        # estimate the cast from near-neutral pixels only (walls, sky, clothing),
        # so skin and dominant coloured objects don't get "corrected" to grey
        mx, mn = out.max(axis=2), out.min(axis=2)
        sat = (mx - mn) / np.maximum(mx, 1e-4)
        mask = (sat < 0.2) & (mx > 0.15) & (mx < 0.95)
        if mask.mean() > 0.02:
            means = out[mask].mean(axis=0)
            gains = np.clip(means.mean() / np.maximum(means, 1e-4), 0.9, 1.1)
            out = np.clip(out * (1 + (gains - 1) * wb)[None, None, :], 0, 1)
    if clahe > 0 and mix > 0:
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
        L = lab[..., 0]
        L8 = np.clip(L * 2.55 + 0.5, 0, 255).astype(np.uint8)
        cl = cv2.createCLAHE(clipLimit=clahe, tileGridSize=(8, 8)).apply(L8).astype(np.float32)
        # apply as a smooth delta so 8-bit quantisation doesn't band the float image
        delta = cv2.GaussianBlur(cl - L8.astype(np.float32), (0, 0), 1.0) / 2.55
        lab[..., 0] = np.clip(L + delta * mix, 0, 100)
        out = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return out


# --------------------------------------------------------------------------- faces
class FaceFixer:
    def __init__(self, model_path: Path, device: torch.device, strength: float, codeformer_w: float):
        try:
            from facexlib.utils.face_restoration_helper import FaceRestoreHelper  # noqa: F401
        except ImportError:
            raise SystemExit("--faces needs facexlib:  pip install facexlib")
        self.net = Net(model_path, device, fp16=False, tile=0, overlap=0)
        self.device = device
        self.strength = strength
        self.w = codeformer_w
        self.is_codeformer = "codeformer" in type(self.net.desc.model).__name__.lower()

    @torch.inference_mode()
    def _restore(self, face_bgr_u8: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(cv2.cvtColor(face_bgr_u8, cv2.COLOR_BGR2RGB)).float() / 255.0
        x = (x.permute(2, 0, 1)[None].to(self.device) - 0.5) / 0.5  # [-1,1]
        m = self.net.desc.model
        y = m(x, weight=self.w) if self.is_codeformer else m(x)
        if isinstance(y, (tuple, list)):
            y = y[0]
        y = ((y.clamp(-1, 1) + 1) / 2)[0].permute(1, 2, 0).cpu().numpy()
        return cv2.cvtColor((y * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)

    def __call__(self, low_rgb: np.ndarray, up_rgb: np.ndarray) -> tuple[np.ndarray, int]:
        """Detect faces on the low-res image, restore, paste onto the upscaled image."""
        from facexlib.utils.face_restoration_helper import FaceRestoreHelper

        scale = up_rgb.shape[1] / low_rgb.shape[1]
        helper = FaceRestoreHelper(
            upscale_factor=scale,
            face_size=512,
            crop_ratio=(1, 1),
            det_model="retinaface_resnet50",
            save_ext="png",
            use_parse=True,
            device=self.device,
        )
        low_bgr = cv2.cvtColor((low_rgb * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
        helper.read_image(low_bgr)
        n = helper.get_face_landmarks_5(only_center_face=False, resize=640, eye_dist_threshold=5)
        if n == 0:
            return up_rgb, 0
        helper.align_warp_face()
        for crop in helper.cropped_faces:
            restored = self._restore(crop)
            restored = cv2.addWeighted(restored, self.strength, crop, 1 - self.strength, 0)
            helper.add_restored_face(restored)
        helper.get_inverse_affine(None)
        # facexlib quantizes its entire canvas. Transfer only the change it made.
        h, w = up_rgb.shape[:2]
        canvas = resize(up_rgb, int(low_rgb.shape[1] * scale), int(low_rgb.shape[0] * scale))
        up_bgr = cv2.cvtColor((canvas * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
        out = helper.paste_faces_to_input_image(upsample_img=up_bgr.copy())
        delta = cv2.subtract(out, up_bgr, dtype=cv2.CV_32F)
        if delta.shape[:2] != (h, w):
            delta = cv2.resize(delta, (w, h))
        return np.clip(up_rgb + delta[..., ::-1] / 255, 0, 1), n


# --------------------------------------------------------------------------- generative
def freq_blend(base: np.ndarray, gen: np.ndarray, sigma: float) -> np.ndarray:
    """Low frequencies (colour, tone, structure) from `base`, fine detail from `gen`.
    Stops a generative model from shifting colours or repainting larger shapes."""
    k = int(sigma * 6) | 1
    low_b = cv2.GaussianBlur(base, (k, k), sigma)
    low_g = cv2.GaussianBlur(gen, (k, k), sigma)
    np.subtract(gen, low_g, out=low_g)
    low_b += low_g
    return np.clip(low_b, 0, 1, out=low_b)


def seedvr2_python(sv_dir: Path, override: str | None) -> str:
    if override:
        return override
    for cand in (sv_dir / ".venv" / "bin" / "python", sv_dir / ".venv" / "Scripts" / "python.exe"):
        if cand.exists():
            return str(cand)
    return sys.executable


def _tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    """Equal-size tiles covering [0, length), evenly spread so neighbours overlap >= `overlap`."""
    if length <= tile:
        return [0]
    if not 0 <= overlap < tile:
        raise ValueError("SeedVR2 overlap must be smaller than the tile after scaling")
    n = int(np.ceil((length - overlap) / (tile - overlap)))
    return [int(round(v)) for v in np.linspace(0, length - tile, n)]


def _feather(n: int, ramp: int, lo: bool, hi: bool) -> np.ndarray:
    """1-D weight: linear ramps over `ramp` px on the sides that have a neighbour."""
    w = np.ones(n, np.float32)
    r = min(ramp, n // 2)
    if r > 0:
        ramp_v = (np.arange(r, dtype=np.float32) + 0.5) / r
        if lo:
            w[:r] = ramp_v
        if hi:
            w[n - r:] = ramp_v[::-1]
    return w


def read_seedvr2(path: Path) -> np.ndarray:
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.dtype != np.uint16 or raw.ndim != 3 or raw.shape[2] != 3:
        raise ValueError(f"Expected 16-bit RGB output from SeedVR2 at {path}")
    return cv2.cvtColor(raw, cv2.COLOR_BGR2RGB).astype(np.float32) / 65535


def run_seedvr2(jobs: list["Job"], args, tmp: Path) -> None:
    """SeedVR2's DiT activations grow with the output size and are not tiled by the CLI
    (only the VAE is), so a full frame out of a phone runs out of VRAM long before the
    weights do — block swapping does not help. Feed it overlapping tiles of
    `--seedvr2-tile` output px instead and feather them back together."""
    tile_out = args.seedvr2_tile
    if tile_out <= 0:
        _run_seedvr2(jobs, args, tmp)
        for j in jobs:
            j.gen = read_seedvr2(j.generated_path)
        return

    plan = []  # (job, scale, tile_w, tile_h, [(x, y, subjob)])
    subjobs: list[Job] = []
    for j in jobs:
        h, w = j.clean.shape[:2]
        f = j.target_short / min(h, w)
        tw, th = min(w, int(round(tile_out / f))), min(h, int(round(tile_out / f)))
        if min(tw, th) < 1:
            raise ValueError("SeedVR2 tile too small for requested scale")
        if (tw, th) == (w, h):
            subjobs.append(j)
            plan.append((j, f, tw, th, None))
            continue
        ov = math.ceil(args.seedvr2_tile_overlap / f)
        tiles = []
        for y in _tile_starts(h, th, ov):
            for x in _tile_starts(w, tw, ov):
                sj = Job(src=j.src, key=f"{j.key}_t{y:05d}_{x:05d}", meta=j.meta,
                         clean=j.clean[y:y + th, x:x + tw], target_short=int(round(min(tw, th) * f)))
                tiles.append((x, y, sj))
                subjobs.append(sj)
        log(f"  [seedvr2] {j.src.name}: {len(tiles)} tiles of {tw}×{th} px", args.quiet)
        plan.append((j, f, tw, th, tiles))

    _run_seedvr2(subjobs, args, tmp)

    for j, f, tw, th, tiles in plan:
        if tiles is None:
            j.gen = read_seedvr2(j.generated_path)
            continue
        h, w = j.clean.shape[:2]
        W, H = int(round(w * f)), int(round(h * f))
        ow, oh = int(round(tw * f)), int(round(th * f))
        acc = np.zeros((H, W, 3), np.float32)
        wsum = np.zeros((H, W, 1), np.float32)
        ramp = args.seedvr2_tile_overlap
        for x, y, sj in tiles:
            X, Y = min(int(round(x * f)), W - ow), min(int(round(y * f)), H - oh)
            g = resize(read_seedvr2(sj.generated_path), ow, oh)
            wy = _feather(oh, ramp, Y > 0, Y + oh < H)
            wx = _feather(ow, ramp, X > 0, X + ow < W)
            wt = (wy[:, None] * wx[None, :])[..., None]
            acc[Y:Y + oh, X:X + ow] += g * wt
            wsum[Y:Y + oh, X:X + ow] += wt
        if wsum.min() <= 0:
            raise ValueError("SeedVR2 tiles left uncovered pixels. Increase overlap.")
        acc /= wsum
        j.gen = acc


def _run_seedvr2(jobs: list["Job"], args, tmp: Path) -> None:
    sv_dir = Path(args.seedvr2_dir).expanduser().resolve()
    cli = sv_dir / "inference_cli.py"
    if not cli.exists():
        raise SystemExit(f"SeedVR2 CLI not found at {cli} (set --seedvr2-dir)")

    # SeedVR2 takes a single target short side per call -> group by target
    groups: dict[int, list[Job]] = {}
    for j in jobs:
        groups.setdefault(j.target_short, []).append(j)

    for gi, (res, group) in enumerate(groups.items()):
        indir, outdir = tmp / f"sv_in_{gi}", tmp / f"sv_out_{gi}"
        indir.mkdir()
        outdir.mkdir()
        for j in group:
            img = j.clean
            if args.seedvr2_prescale_mp > 0:
                h, w = img.shape[:2]
                f = (args.seedvr2_prescale_mp * 1e6 / (h * w)) ** 0.5
                if f < 1:
                    img = resize(img, max(16, int(w * f)), max(16, int(h * f)))
            pixels = np.rint(np.clip(img, 0, 1) * 65535).astype(np.uint16)
            if not cv2.imwrite(str(indir / f"{j.key}.png"), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)):
                raise OSError("Could not write SeedVR2 input")
            del pixels

        cmd = [
            seedvr2_python(sv_dir, args.seedvr2_python), str(Path(__file__).with_name("seedvr2_image.py").resolve()),
            str(cli), str(indir),
            "--output", str(outdir),
            "--output_format", "png",
            "--dit_model", args.seedvr2_model,
            "--resolution", str(res),
            "--batch_size", "1",
            "--color_correction", "lab",
            "--vae_encode_tiled", "--vae_decode_tiled",
            "--attention_mode", args.seedvr2_attention,
            "--seed", str(args.seed),
        ]  # fmt: skip
        if args.seedvr2_model_dir:
            cmd += ["--model_dir", str(Path(args.seedvr2_model_dir).expanduser().resolve())]
        if args.seedvr2_blocks_to_swap > 0:
            cmd += ["--blocks_to_swap", str(args.seedvr2_blocks_to_swap), "--swap_io_components",
                    "--dit_offload_device", "cpu", "--vae_offload_device", "cpu"]  # fmt: skip
        if len(group) > 1 and args.seedvr2_blocks_to_swap > 0:
            cmd += ["--cache_dit", "--cache_vae"]

        log(f"  [seedvr2] {len(group)} image(s) → short side {res}px", args.quiet)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        r = subprocess.run(cmd, cwd=sv_dir)
        if r.returncode != 0:
            raise RuntimeError("SeedVR2 failed (see output above)")

        # The CLI's output naming has changed between versions; search the likely places.
        search = [outdir, indir.parent / f"{indir.name}_upscaled", indir]
        for j in group:
            hit = None
            for d in search:
                cands = [c for c in d.rglob(f"{glob.escape(j.key)}*.png") if c != indir / f"{j.key}.png"]
                if cands:
                    hit = max(cands, key=lambda c: c.stat().st_mtime)
                    break
            if hit is None:
                raise RuntimeError(f"SeedVR2 output for {j.src.name} not found in {outdir}")
            # Read one generated tile at a time during compositing.
            j.generated_path = hit


# --------------------------------------------------------------------------- pipeline
@dataclass
class Job:
    src: Path
    key: str
    meta: Loaded
    original: np.ndarray = None
    clean: np.ndarray = None
    gen: np.ndarray | None = None
    generated_path: Path | None = None
    target_wh: tuple[int, int] = (0, 0)
    target_short: int = 0
    notes: list[str] = field(default_factory=list)


def lpips_check(jobs: list[Job], outputs: list[np.ndarray], device, threshold: float, quiet: bool):
    try:
        import lpips
    except ImportError:
        log("  [check] skipped: pip install lpips", quiet)
        return
    try:
        net = lpips.LPIPS(net="alex", verbose=False).to(device)
    except Exception as e:  # e.g. backbone weights can't be downloaded
        log(f"  [check] skipped: {e}", quiet)
        return
    for j, out in zip(jobs, outputs):
        h, w = j.original.shape[:2]
        f = min(1.0, 768 / max(h, w))  # compare at a modest size
        if int(min(h, w) * f) < 32:
            j.notes.append("LPIPS skipped (image too small)")
            continue
        a = resize(j.original, int(w * f), int(h * f))
        b = resize(resize(out, w, h), int(w * f), int(h * f))
        ta = torch.from_numpy(a).permute(2, 0, 1)[None].to(device) * 2 - 1
        tb = torch.from_numpy(b).permute(2, 0, 1)[None].to(device) * 2 - 1
        with torch.inference_mode():
            d = float(net(ta, tb))
        flag = "  ⚠ large perceptual change" if d > threshold else ""
        j.notes.append(f"LPIPS {d:.3f}{flag}")


def validate_args(ap, args):
    for name, value in vars(args).items():
        if isinstance(value, float) and not math.isfinite(value):
            ap.error(f"--{name.replace('_', '-')} must be finite")
    if args.scale <= 0 or args.max_side <= 0:
        ap.error("--scale and --max-side must be positive")
    if not 0 <= args.quality <= 100:
        ap.error("--quality must be between 0 and 100")
    if args.jpeg_qf is not None and not 5 <= args.jpeg_qf <= 95:
        ap.error("--jpeg-qf must be between 5 and 95")
    for name in ("jpeg_strength", "denoise_strength", "sr_strength", "wb", "contrast", "face_strength", "codeformer_w"):
        if not 0 <= getattr(args, name) <= 1:
            ap.error(f"--{name.replace('_', '-')} must be between 0 and 1")
    for name in ("tile", "overlap", "seedvr2_tile", "seedvr2_tile_overlap", "seedvr2_blocks_to_swap",
                 "seedvr2_prescale_mp", "guard", "clahe", "check_threshold"):
        if (getattr(args, name) or 0) < 0:
            ap.error(f"--{name.replace('_', '-')} cannot be negative")
    if args.seedvr2_tile and args.seedvr2_tile_overlap >= args.seedvr2_tile:
        ap.error("--seedvr2-tile-overlap must be smaller than --seedvr2-tile")
    if args.zoom:
        try:
            values = [float(v) for v in args.zoom.split(",")]
            if len(values) != 4 or not all(map(math.isfinite, values)) or min(values[2:]) <= 0:
                raise ValueError
        except ValueError:
            ap.error("--zoom expects finite x,y,w,h with positive width and height")
    if Path(args.suffix).name != args.suffix:
        ap.error("--suffix cannot contain a directory")


def adaptive_weights(guide: np.ndarray, denoise: float, sr: float) -> tuple[np.ndarray, np.ndarray]:
    """Estimate structure on the full native frame, before tone and SR.

    Use the SCUNet prediction as guidance so sensor noise is less likely to
    count as detail. A broad edge retains its slope under stronger smoothing,
    while fine texture or a crisp edge loses more gradient energy.
    """
    gray = cv2.cvtColor(guide, cv2.COLOR_RGB2GRAY) * 255

    def gradient_rms(sigma):
        smooth = cv2.GaussianBlur(gray, (0, 0), sigma)
        dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, scale=0.125)
        dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, scale=0.125)
        # A running box sum can undershoot zero by roundoff after a bright edge.
        energy = cv2.blur(dx * dx + dy * dy, (17, 17))
        return np.sqrt(np.maximum(energy, 0, out=energy), out=energy)

    fine = gradient_rms(0.9)
    coarse = gradient_rms(3.2)
    # Continuous gates in 8-bit luminance units per source pixel. Suppress
    # unstable ratios on flat patches and soften transitions across edges.
    structure = np.clip((fine - 0.45) / 1.65, 0, 1)
    sharpness = np.clip((fine / (coarse + 0.1) - 1.05) / 0.65, 0, 1)
    detail = cv2.GaussianBlur(structure * sharpness, (0, 0), 4)
    structure = cv2.GaussianBlur(structure, (0, 0), 4)
    denoise_map = denoise * (1 - 0.22 * structure - 0.33 * detail)
    sr_map = sr * (0.12 + 0.53 * detail)
    if not np.isfinite(denoise_map).all() or not np.isfinite(sr_map).all():
        raise ValueError("Non-finite adaptive weights. Retry with --fp32.")
    return denoise_map, sr_map


def consistent_sr_weights(restored, enhanced, weights):
    """Reduce SR where its low-resolution prediction disagrees with the source.

    A sustained difference above ~9 levels in 8-bit RGB triggers attenuation.
    This checks coarse structure only. It cannot verify generated fine detail.
    """
    h, w = restored.shape[:2]
    observed = resize(enhanced, w, h)
    error = np.mean(cv2.absdiff(observed, restored), axis=2)
    error = cv2.GaussianBlur(error, (0, 0), 3)
    excess = np.maximum(error - 0.035, 0) / 0.025
    return weights / (1 + excess * excess)


def spatial_blend(base, processed, weights):
    """Blend in strips to bound temporary memory at the output resolution."""
    h, w = base.shape[:2]
    if weights.shape != (h, w):
        weights = cv2.resize(weights, (w, h), interpolation=cv2.INTER_LINEAR)
    out = np.empty_like(base)
    for y in range(0, h, 128):
        rows = slice(y, y + 128)
        out[rows] = base[rows] + (processed[rows] - base[rows]) * weights[rows, :, None]
    return out


def mix_sr(restored, enhanced, strength):
    """Apply the strength after any generative guard and before face restoration."""
    h, w = enhanced.shape[:2]
    base = resize(restored, w, h)
    # Reuse the resize buffer for large photos. Never write into the source.
    dst = None if base is restored else base
    return cv2.addWeighted(base, 1 - strength, enhanced, strength, 0, dst=dst)


def use_jpeg(src, args):
    return (args.jpeg_strength > 0 and not args.no_jpeg and
            (args.jpeg or args.jpeg_qf is not None or src.suffix.lower() in (".jpg", ".jpeg")))


def output_paths(src, args, outdir):
    """Choose one unused stem for the final file and all requested stages."""
    stem = src.stem + ("_zoom" if args.zoom else "") + args.suffix
    stages = []
    if args.save_stages:
        if args.adaptive:
            stages.extend(["denoise_weight", "sr_weight"])
        if use_jpeg(src, args):
            stages.append("1_jpeg")
        if not args.no_denoise and args.denoise_strength:
            stages.append("2_denoise")
        if not args.no_tone:
            stages.append("3_tone")
        stages.append("4_sr")
        if args.mode == "gen":
            stages.append(f"5_{args.backend}_raw")
    i = 1
    while True:
        number = "" if i == 1 else f"_{i}"
        dst = outdir / f"{stem}{number}.{args.format}"
        paths = {name: outdir / "stages" / f"{src.stem}{number}_{name}.png" for name in stages}
        if not any(path.exists() for path in (dst, *paths.values())):
            return dst, paths
        i += 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Zoom. Enhance. Local AI enhancement for low-quality phone photos.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("inputs", nargs="+", help="image files, folders or globs")
    ap.add_argument("-o", "--outdir", default="enhanced",
                    help="save each completed image here, adding _2, _3, etc. for existing names")
    ap.add_argument("--format", default="png", choices=["png", "jpg", "webp", "tif"],
                    help="tif = 16-bit TIFF, jpg composites transparency on white")
    ap.add_argument("--quality", type=int, default=95, help="jpg/webp quality")
    ap.add_argument("--suffix", default="_enhanced")
    ap.add_argument("--mode", choices=["fast", "gen"],
                    help="legacy shortcut: fast = realesrgan, gen = seedvr2")
    ap.add_argument("--backend", choices=["realesrgan", "seedvr2", "kandinsky"],
                    help="SR backend (default realesrgan). Generative backends use --guard.")
    ap.add_argument("--kandinsky-creativity", type=int, choices=range(9), default=argparse.SUPPRESS,
                    help=f"Kandinsky creativity 0..8 (default {Kandinsky.DEFAULT_CREATIVITY})")
    ap.add_argument("--scale", type=float, default=2.0, help="scale vs. input (1 = native resolution, generative models still run)")
    ap.add_argument("--max-side", type=int, default=8192, help="cap on the longest output edge")
    ap.add_argument("--zoom", metavar="X,Y,W,H",
                    help="crop region first (fractions 0-1 or pixels). You know why.")

    g = ap.add_argument_group("restoration")
    jpeg = g.add_mutually_exclusive_group()
    jpeg.add_argument("--no-jpeg", action="store_true", help="skip FBCNN")
    jpeg.add_argument("--jpeg", action="store_true", help="force FBCNN on non-JPEG sources too")
    g.add_argument("--jpeg-qf", type=int, default=None,
                   help="force JPEG quality for FBCNN (5-95); default = auto-predict")
    g.add_argument("--jpeg-strength", type=float, default=1.0, help="blend 0..1")
    g.add_argument("--adaptive", action="store_true",
                   help="vary denoising and SR by local detail. Strength flags scale both maps. "
                        "Use --save-stages to inspect native-resolution weights (white = 1).")
    g.add_argument("--no-denoise", action="store_true", help="skip SCUNet")
    g.add_argument("--denoise-model", default="scunet", choices=["scunet", "scunet-gan"])
    g.add_argument("--denoise-strength", type=float, default=0.8,
                   help="blend 0..1; <1 keeps some texture/grain")
    g.add_argument("--no-tone", action="store_true")
    g.add_argument("--wb", type=float, default=0.5, help="white balance strength 0..1 (from neutral pixels)")
    g.add_argument("--clahe", type=float, default=2.0, help="CLAHE clip limit (0 = off)")
    g.add_argument("--contrast", type=float, default=0.4, help="how much of the CLAHE result to mix in 0..1")

    g = ap.add_argument_group("upscaling")
    g.add_argument("--sr-strength", type=float, default=1.0,
                   help="blend final SR with resized restored pixels (0 = resize only, 1 = full SR)")
    g.add_argument("--sr-model", default=None,
                   help="path to any spandrel SR model (e.g. from openmodeldb.info); default Real-ESRGAN x4plus")
    g.add_argument("--guard", type=float, default=argparse.SUPPRESS,
                   help=f"frequency blend in output pixels (0 = off, Kandinsky default {Kandinsky.DEFAULT_GUARD:g}, SeedVR2 default ≈ 1.5×scale)")

    g = ap.add_argument_group("faces")
    g.add_argument("--faces", action="store_true", help="restore faces (needs facexlib)")
    g.add_argument("--face-model", default="gfpgan", choices=["gfpgan", "codeformer"])
    g.add_argument("--face-strength", type=float, default=0.6, help="blend 0..1")
    g.add_argument("--codeformer-w", type=float, default=0.7, help="CodeFormer fidelity (1 = faithful)")

    g = ap.add_argument_group("SeedVR2 (gen mode)")
    g.add_argument("--seedvr2-dir", default=str(Path(__file__).resolve().parent / "ComfyUI-SeedVR2_VideoUpscaler"))
    g.add_argument("--seedvr2-python", default=None,
                   help="python for SeedVR2; default: <seedvr2-dir>/.venv if present, else this python")
    g.add_argument("--seedvr2-model", default="seedvr2_ema_3b_fp8_e4m3fn.safetensors",
                   help="7B on 16 GB: seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors + --seedvr2-blocks-to-swap 16")
    g.add_argument("--seedvr2-model-dir", default=None)
    g.add_argument("--seedvr2-blocks-to-swap", type=int, default=0)
    g.add_argument("--seedvr2-tile", type=int, default=1536,
                   help="process in tiles of this many OUTPUT px per side (0 = whole frame; needs lots of VRAM)")
    g.add_argument("--seedvr2-tile-overlap", type=int, default=192, help="tile overlap in output px")
    g.add_argument("--seedvr2-attention", default="sdpa",
                   choices=["sdpa", "flash_attn_2", "flash_attn_3", "sageattn_2", "sageattn_3"])
    g.add_argument("--seedvr2-prescale-mp", type=float, default=0.0,
                   help="downscale input to N megapixels before SeedVR2 (≈0.35 helps on very degraded images)")

    g = ap.add_argument_group("misc")
    g.add_argument("--check", action="store_true", help="LPIPS perceptual distance (cannot detect hallucinations)")
    g.add_argument("--check-threshold", type=float, default=0.35)
    g.add_argument("--model-dir", default=str(Path(__file__).resolve().parent / "models"))
    g.add_argument("--device", default="auto", help="auto, cuda, cuda:1, mps, cpu")
    g.add_argument("--fp32", action="store_true", help="disable half precision for Spandrel and Kandinsky")
    g.add_argument("--tile", type=int, default=512, help="tile size in input px (0 = no tiling)")
    g.add_argument("--overlap", type=int, default=32)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--save-stages", action="store_true", help="also save intermediate images")
    g.add_argument("-q", "--quiet", action="store_true")
    return ap


def finalize_args(ap: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    """Resolve the defaults that depend on other options, then validate."""
    if args.backend is None:
        args.backend = "seedvr2" if args.mode == "gen" else "realesrgan"
    mode = "fast" if args.backend == "realesrgan" else "gen"
    if args.mode and args.mode != mode:
        ap.error("--mode conflicts with --backend")
    args.mode = mode
    args.guard = getattr(args, "guard", Kandinsky.DEFAULT_GUARD if args.backend == "kandinsky" else None)
    if args.backend == "kandinsky":
        args.kandinsky_creativity = getattr(args, "kandinsky_creativity", Kandinsky.DEFAULT_CREATIVITY)
    elif hasattr(args, "kandinsky_creativity"):
        ap.error("--kandinsky-creativity requires --backend kandinsky")
    validate_args(ap, args)
    return args


def pick_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available()
                            else "mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(spec)


def restore(img: np.ndarray, args, mk, *, jpeg: bool, use_sr: bool, stage=lambda name, img: None):
    """Native-resolution repair: JPEG deblocking, denoise and automatic tone.

    Returns the restored image and, with --adaptive, the per-pixel SR weights
    that upscale_stage applies later (estimated here, before tone, from the
    denoiser's prediction)."""
    if jpeg:
        img = blend(img, mk("fbcnn", FBCNNNet, qf=args.jpeg_qf)(img), args.jpeg_strength)
        stage("1_jpeg", img)
    denoise = 0 if args.no_denoise else args.denoise_strength
    prediction = mk(args.denoise_model)(img) if denoise else None
    sr_weights = None
    if args.adaptive:
        guide = prediction if prediction is not None else cv2.GaussianBlur(img, (0, 0), 1.2)
        den_weights, sr_weights = adaptive_weights(guide, denoise, args.sr_strength if use_sr else 0)
        stage("denoise_weight", den_weights)
        if denoise:
            img = spatial_blend(img, prediction, den_weights)
        del den_weights, guide
    elif denoise:
        img = blend(img, prediction, denoise)
    del prediction
    if denoise:
        stage("2_denoise", img)
    if not args.no_tone:
        img = auto_tone(img, args.wb, args.clahe, args.contrast)
        stage("3_tone", img)
    return img, sr_weights


def upscale_stage(j: Job, args, backend: Backend, baseline: Backend, mdir: Path, device,
                  sr_weights=None, use_sr=True, stage=lambda name, img: None) -> np.ndarray:
    """SR to j.target_wh from j.clean, the generative guard, the adaptive or
    fixed strength blend and optional face restoration."""
    img = j.clean
    h, w = img.shape[:2]
    tw, th = j.target_wh
    if not args.sr_strength:
        result = resize(img, tw, th)
    elif args.mode == "fast":
        result = backend.run(j)
    else:
        sigma = args.guard if args.guard is not None else max(1.5, 1.5 * tw / w)
        if sigma:
            base = baseline.run(j)
            if (tw, th) != (w, h):
                stage("4_sr", base)
        gen = backend.run(j)
        stage(f"5_{args.backend}_raw", gen)
        if sigma:
            result = freq_blend(base, gen, sigma)
            del base
        else:
            result = gen
        del gen
    if (tw, th) != (w, h) and (args.mode == "fast" or not args.sr_strength):
        stage("4_sr", result)

    if sr_weights is not None:
        if use_sr:
            sr_weights = consistent_sr_weights(img, result, sr_weights)
            result = spatial_blend(resize(img, tw, th), result, sr_weights)
        stage("sr_weight", sr_weights)
    elif 0 < args.sr_strength < 1 and result is not img:
        result = mix_sr(img, result, args.sr_strength)

    if args.faces and args.face_strength:
        ff = FaceFixer(ensure_model(args.face_model, mdir), device, args.face_strength, args.codeformer_w)
        result, n = ff(img, result)
        del ff
        j.notes.append(f"{n} face(s)")
    return result


def main() -> None:
    ap = build_parser()
    args = finalize_args(ap, ap.parse_args())

    if not args.quiet:
        banner()

    files = collect_inputs(args.inputs)
    if not files:
        raise SystemExit("no images found")

    device = pick_device(args.device)
    if device.type == "cuda":
        log(f"  device: {torch.cuda.get_device_name(device)}  (torch {torch.__version__})", args.quiet)
    else:
        log(f"  device: {device}  — this will be slow", args.quiet)

    torch.manual_seed(args.seed)
    mdir = Path(args.model_dir)
    outdir = Path(args.outdir)
    fp16 = not args.fp32
    t0 = time.time()

    # Cache CPU models only. Release accelerator weights between stages for SeedVR2.
    @lru_cache(maxsize=3 if device.type == "cpu" else 0)
    def mk(key_or_path: str, cls=Net, **kw) -> Net:
        p = Path(key_or_path) if key_or_path not in MODELS else ensure_model(key_or_path, mdir)
        return cls(p, device, fp16, args.tile, args.overlap, **kw)

    baseline = RealESRGAN(lambda: mk(args.sr_model or "realesrgan"))
    backend: Backend = baseline
    if args.backend == "seedvr2":
        backend = SeedVR2(lambda jobs, tmp: run_seedvr2(jobs, args, tmp))
    elif args.backend == "kandinsky":
        backend = Kandinsky(mdir / KANDINSKY_MODEL, device, args.fp32, args.kandinsky_creativity)
    log(f"  SR backend: {args.backend}", args.quiet)

    def process(src: Path, index: int) -> None:
        dst, stages = output_paths(src, args, outdir)
        meta = load_image(src)
        if args.zoom:
            x, y, w, h = parse_zoom(args.zoom, meta.rgb.shape[1], meta.rgb.shape[0])
            meta.rgb = meta.rgb[y:y+h, x:x+w].copy()
            if meta.alpha is not None:
                meta.alpha = meta.alpha[y:y+h, x:x+w].copy()
        h, w = meta.rgb.shape[:2]
        scale = min(args.scale, args.max_side / max(w, h))
        tw, th = max(1, round(w * scale)), max(1, round(h * scale))
        j = Job(src, f"{index:06d}", meta, original=meta.rgb, target_wh=(tw, th), target_short=min(tw, th))
        log(f"  {src.name}: {w}×{h}", args.quiet)

        def stage(name, img):
            if args.save_stages and name in stages:
                weight = name.endswith("_weight")
                save_image(img, stages[name], None, None if weight else meta.icc, 100, None if weight else meta.alpha)

        use_sr = bool(args.sr_strength and (args.mode == "gen" or w < tw * 0.98 or h < th * 0.98))
        img, sr_weights = restore(j.original, args, mk, jpeg=use_jpeg(src, args), use_sr=use_sr, stage=stage)
        j.clean = img
        result = upscale_stage(j, args, backend, baseline, mdir, device, sr_weights, use_sr, stage)
        if args.check:
            try:
                lpips_check([j], [result], device, args.check_threshold, args.quiet)
            except RuntimeError as exc:
                print(f"{src}: LPIPS skipped: {exc}", file=sys.stderr)
        save_image(result, dst, meta.exif, meta.icc, args.quality, meta.alpha)
        note = f"  ({', '.join(j.notes)})" if j.notes else ""
        log(f"  ✓ {dst}  {result.shape[1]}×{result.shape[0]}{note}", args.quiet)

    failed = 0
    for i, src in enumerate(files):
        try:
            process(src, i)
        except Exception as exc:
            failed += 1
            print(f"{src}: {type(exc).__name__}: {exc}", file=sys.stderr)
    log(f"  Saved {len(files) - failed}/{len(files)} image(s) in {time.time() - t0:.1f}s.", args.quiet)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
