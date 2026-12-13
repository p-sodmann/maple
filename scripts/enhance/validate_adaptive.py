"""Reproducible 2x restoration benchmark. No external photos required.

Run .venv/bin/python validate_adaptive.py --device cuda [optional photo paths].
Synthetic targets provide known clean pixels. Photo scores measure recovery
after an artificial degradation, not fidelity to an unknown noise-free scene.
"""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

import enhance


VARIANTS = {
    "default": [],
    "balanced": ["--denoise-strength", "0.6", "--sr-strength", "0.35"],
    "adaptive": ["--adaptive"],
}


def chart():
    y, x = np.indices((384, 384), dtype=np.float32)
    flat = 0.1 + 0.12 * x / 384
    texture = 0.45 + 0.09 * np.sin(x * 0.8) * np.cos(y * 0.55) + 0.06 * np.sin((x + y) * 0.3)
    edges = np.where((x + y * 0.37) % 80 < 40, 0.82, 0.2).astype(np.float32)
    blur = cv2.GaussianBlur(edges, (0, 0), 8)
    return np.repeat(np.block([[flat, texture], [edges, blur]])[..., None], 3, axis=2)


def degrade(target, sigma, seed):
    h, w = target.shape[:2]
    low = enhance.resize(target, w // 2, h // 2)
    noise = np.random.default_rng(seed).standard_normal(low.shape, dtype=np.float32)
    return np.clip(low + noise * (sigma / 255), 0, 1)


def regions(label):
    if label == "chart":
        for name, y, x in [("flat", 0, 0), ("texture", 0, 384), ("edges", 384, 0), ("blur", 384, 384)]:
            yield name, np.s_[y+32:y+352, x+32:x+352]
    else:
        yield label, np.s_[32:-32, 32:-32]


def score(target, restored):
    if target.shape != restored.shape or not np.isfinite(restored).all():
        raise ValueError("Invalid restoration dimensions or non-finite pixels")
    mse = np.mean(np.square(target - restored), dtype=np.float64)
    return float(-10 * np.log10(max(mse, 1e-12)))


def run(folder, photos, device):
    targets = {"chart": chart()}
    for i, photo in enumerate(photos):
        rgb = enhance.load_image(photo).rgb
        h, w = rgb.shape[:2]
        side = min(768, h, w) // 2 * 2
        if side < 128:
            raise ValueError(f"{photo} is too small for a benchmark crop")
        x, y = (w-side)//2, (h-side)//2
        targets[f"{i:02d}_{photo.stem}"] = rgb[y:y+side, x:x+side].copy()
        del rgb

    inputs = folder / "inputs"
    cases = []
    for label, target in targets.items():
        enhance.save_image(target, folder / "reference" / f"{label}.png", None, None, 100)
        for sigma in (0, 6, 18):
            name = f"{label}_noise{sigma}.png"
            enhance.save_image(degrade(target, sigma, 42), inputs / name, None, None, 100)
            cases.append((label, sigma, name))

    for variant, flags in VARIANTS.items():
        # Keep tone fixed so the metric measures restoration rather than a colour change.
        subprocess.run([sys.executable, str(Path(enhance.__file__)), str(inputs), "--device", device,
                        "--no-tone", "--scale", "2", "--suffix", "", "--quiet",
                        "-o", str(folder / variant), *flags], check=True)

    with (folder / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["region", "noise_sd_8bit", "lanczos_db", *(k + "_db" for k in VARIANTS)])
        for label, sigma, name in cases:
            target = targets[label]
            low = enhance.load_image(inputs / name).rgb
            results = [enhance.resize(low, target.shape[1], target.shape[0])]
            results.extend(enhance.load_image(folder / v / name).rgb for v in VARIANTS)
            for region, index in regions(label):
                writer.writerow([region, sigma, *(f"{score(target[index], r[index]):.3f}" for r in results)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", nargs="*", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("-o", type=Path, default=Path(__file__).parent / "enhanced")
    args = parser.parse_args()
    args.o.mkdir(exist_ok=True, parents=True)
    output = Path(tempfile.mkdtemp(prefix="validation_", dir=args.o))
    print(output, flush=True)
    run(output, args.photos, args.device)
    print((output / "scores.csv").read_text())
