"""Compare Kandinsky 2x settings on a validate_adaptive.py dataset."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
import torch

import enhance as e
from validate_adaptive import chart, regions, score

GUARDS = (0, 1.5, 3, 6, 12)


def ssim(a, b):
    """Mean luminance SSIM with an 11x11 Gaussian window, excluding the border."""
    def smooth(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)[5:-5, 5:-5]

    x, y = (cv2.cvtColor(v, cv2.COLOR_RGB2GRAY) for v in (a, b))
    mx, my = smooth(x), smooth(y)
    luminance = (2 * mx * my + 0.01**2) / (mx**2 + my**2 + 0.01**2)
    variance = smooth(x*x) - mx*mx + smooth(y*y) - my*my
    covariance = smooth(x*y) - mx*my
    return float(np.mean(luminance * (2 * covariance + 0.03**2) / (variance + 0.03**2)))


def variants(base, raw):
    for sigma in GUARDS:
        yield sigma, e.freq_blend(base, raw, sigma) if sigma else raw


def predictions(device, model_dir):
    """Reuse the same three models for the scored cases and native previews."""
    def load(name):
        return e.Net(e.ensure_model(name, model_dir), device, True, 512, 32)

    denoise = load("scunet")
    sr = load("realesrgan")
    baseline = e.RealESRGAN(lambda: sr)
    backend = e.Kandinsky(model_dir / e.KANDINSKY_MODEL, device)

    def predict(path, native=False):
        meta = e.load_image(path)
        rgb = meta.rgb
        if native:
            # Match the 512px field of view of the existing IMG_2074 crops.
            y, x = [max(0, (n - 512) // 2) for n in rgb.shape[:2]]
            rgb = rgb[y:y+512, x:x+512].copy()
        clean = e.blend(rgb, denoise(rgb), 0.8)
        if native:
            clean = e.auto_tone(clean, 0.5, 2, 0.4)
        h, w = clean.shape[:2]
        job = e.Job(path, path.stem, meta, clean=clean, target_wh=(2*w, 2*h))
        return job, baseline.run(job), rgb

    def sweep(job, base):
        for level in range(9):
            backend.creativity = level
            for guard, image in variants(base, backend.run(job)):
                yield level, guard, image

    return predict, sweep


def run(dataset, output, device, model_dir, previews=False):
    paths = sorted((dataset / "inputs").glob("*_noise*.png"))
    if not paths:
        raise ValueError(f"No validation inputs under {dataset}")
    predict, sweep = predictions(device, model_dir)
    start = time.monotonic()
    with (output / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["region", "noise", "creativity", "guard", "psnr_db", "ssim"])
        for path in paths:
            label, noise = path.stem.rsplit("_noise", 1)
            target = chart() if label == "chart" else e.load_image(dataset / "reference" / f"{label}.png").rgb
            job, base, _ = predict(path)
            if target.shape != base.shape:
                raise ValueError(f"Expected a 2x reference for {path.name}")
            for level, guard, image in sweep(job, base):
                # Match the 8-bit PNG export in benchmark_backends.py.
                pixels = (np.clip(image, 0, 1) * 255 + 0.5).astype(np.uint8).astype(np.float32) / 255
                for region, crop in regions(label):
                    a, b = target[crop], pixels[crop]
                    writer.writerow([region, noise, level, guard, f"{score(a, b):.5f}", f"{ssim(a, b):.6f}"])
            stream.flush()
            print(f"{path.name} done after {time.monotonic()-start:.1f}s", flush=True)
    if not previews:
        return

    for path in sorted((dataset / "reference").glob("*.png")):
        if path.stem == "chart":
            continue
        job, base, rgb = predict(path, native=True)
        h, w = rgb.shape[:2]
        folder = output / "previews" / path.stem

        def save(name, pixels):
            detail = pixels[max(0,h-300):h+300, max(0,w-300):w+300]
            e.save_image(detail, folder / f"{name}.png", None, None, 100)

        save("source", e.resize(rgb, 2*w, 2*h))
        save("baseline", base)
        for level, guard, image in sweep(job, base):
            save(f"{level}_{guard}", image)
        print(f"Previews ready for {path.stem}", flush=True)


def report(output):
    with (output / "scores.csv").open(newline="") as stream:
        rows = list(csv.reader(stream))[1:]
    scenes = sorted(p.name for p in (output / "previews").glob("*") if p.is_dir())
    data = {"rows": rows, "scenes": scenes, "guards": GUARDS}
    template = Path(__file__).with_name("kandinsky_report.html").read_text()
    encoded = json.dumps(data).replace("<", r"\u003c")
    (output / "index.html").write_text(template.replace("__DATA__", encoded))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).parent / "models")
    parser.add_argument("--previews", action="store_true", help="also render native photo comparisons")
    args = parser.parse_args()
    folder = Path(tempfile.mkdtemp(prefix="kandinsky_", dir=args.dataset))
    print(folder, flush=True)
    torch.manual_seed(42)
    run(args.dataset, folder, torch.device(args.device), args.model_dir, args.previews)
    report(folder)
