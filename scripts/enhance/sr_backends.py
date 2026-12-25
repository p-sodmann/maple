"""SR adapters. Every backend returns float32 HWC RGB at the requested size."""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Protocol

import cv2
import numpy as np
import torch

if TYPE_CHECKING:
    from enhance import Job, Net

KANDINSKY_MODEL = "Kandinsky-ImageSR-2.0"
KANDINSKY_REVISION = "124c46dec91d01085e2f13cb791bb8ca04ff5722"


class Backend(Protocol):
    def run(self, job: Job) -> np.ndarray: ...


@dataclass
class RealESRGAN:
    load: Callable[[], Net]

    def run(self, job: Job) -> np.ndarray:
        tw, th = job.target_wh
        h, w = job.clean.shape[:2]
        if w < tw * 0.98 or h < th * 0.98:
            return upscale(job.clean, job.target_wh, self.load())
        return resize(job.clean, tw, th)


@dataclass
class SeedVR2:
    # Keep the existing standalone CLI and its temporary tile workspace.
    generate: Callable[[list[Job], Path], None]

    def run(self, job: Job) -> np.ndarray:
        with tempfile.TemporaryDirectory(prefix="enhance_") as td:
            self.generate([job], Path(td))
        result, job.gen = job.gen, None
        if result is None:
            raise RuntimeError("SeedVR2 returned no image")
        return resize(result, *job.target_wh)


class Kandinsky:
    """Lazy local ImageSR 2.0 pipeline, reused across a batch."""

    DEFAULT_CREATIVITY = 3
    DEFAULT_GUARD = 6.0

    def __init__(self, path: Path, device: torch.device, fp32=False, creativity=DEFAULT_CREATIVITY):
        self.path = path
        self.device = device
        self.fp32 = fp32
        self.creativity = creativity
        self.pipe = None

    REQUIRED = ["model_index.json", "transformer/config.json", "vae/config.json",
                "transformer/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors"]

    def has_files(self) -> bool:
        return all((self.path / name).is_file() for name in self.REQUIRED)

    def ensure_files(self) -> None:
        """Download the weights (about 8 GB) if they are not here yet."""
        if self.has_files():
            return
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError("Kandinsky requires uv sync --extra kandinsky") from exc
        snapshot_download(
            repo_id=f"kandinskylab/{KANDINSKY_MODEL}", revision=KANDINSKY_REVISION,
            local_dir=self.path, allow_patterns=self.REQUIRED,
        )

    def _load(self):
        try:
            from kandinsky_image_sr import KandinskyImageSRPipeline
        except ImportError as exc:
            raise RuntimeError("Kandinsky requires uv sync --extra kandinsky") from exc
        self.ensure_files()
        dtype = torch.float32 if self.fp32 or self.device.type != "cuda" else torch.bfloat16
        pipe = KandinskyImageSRPipeline.from_pretrained(
            str(self.path), dtype=dtype, local_files_only=True,
        )
        return pipe.to(self.device)

    @torch.inference_mode()
    def run(self, job: Job) -> np.ndarray:
        if self.pipe is None:
            self.pipe = self._load()
        h, w = job.clean.shape[:2]
        tw, th = job.target_wh
        # The baked transformer has fixed 1024px output tiles. Choose the
        # smallest native factor covering the target and resize once at the end.
        factor = next((f for f in (1, 2, 4) if w*f >= tw and h*f >= th), 4)
        result = self.pipe(
            image=job.clean, upscale_factor=factor, creativity=self.creativity, output_type="np",
        ).images[0]
        if result.shape != (h * factor, w * factor, 3) or not np.isfinite(result).all():
            raise ValueError("Invalid Kandinsky output")
        return resize(np.ascontiguousarray(result, dtype=np.float32), tw, th)


def resize(rgb: np.ndarray, w: int, h: int) -> np.ndarray:
    H, W = rgb.shape[:2]
    if (W, H) == (w, h):
        return rgb
    interp = cv2.INTER_AREA if w < W else cv2.INTER_LANCZOS4
    return np.clip(cv2.resize(rgb, (w, h), interpolation=interp), 0, 1)


def upscale(rgb, target, net):
    tw, th = target
    if net.scale <= 1 or net.desc.input_channels != 3 or net.desc.output_channels != 3:
        raise ValueError("--sr-model must be an RGB upscaler with scale greater than 1")
    while rgb.shape[1] < tw * 0.98 or rgb.shape[0] < th * 0.98:
        h, w = rgb.shape[:2]
        factor = tw // w
        if factor > 1 and net.scale % factor == 0 and (w * factor, h * factor) == target:
            result = net(rgb, output_scale=factor)
            if result.shape[:2] != (th, tw):
                raise ValueError("SR model returned unexpected image dimensions")
            return result
        rgb = net(rgb)
        if rgb.shape[1] <= w or rgb.shape[0] <= h:
            raise ValueError("SR model did not increase image dimensions")
    return resize(rgb, tw, th)


