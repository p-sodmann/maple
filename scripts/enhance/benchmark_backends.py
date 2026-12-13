"""Benchmark direct 2x SR on a validate_adaptive.py dataset, without tone or guard."""
import argparse
import csv
import json
import os
from pathlib import Path
from urllib.parse import quote
import subprocess
import sys
import time

import enhance
from validate_adaptive import chart, regions, score

BACKENDS = ("realesrgan", "seedvr2", "kandinsky")


def benchmark(dataset, output, device, selected):
    inputs = dataset / "inputs"
    cases = sorted(inputs.glob("*_noise*.png"))
    if not cases:
        raise ValueError(f"No validation inputs under {inputs}")
    output.mkdir(parents=True, exist_ok=True)
    for name in selected:
        destination = output / name
        destination.mkdir()  # Never mix old and new results.
        command = [sys.executable, "-B", str(Path(enhance.__file__)), str(inputs), "--device", device,
                   "--backend", name, "--scale", "2", "--no-tone", "--guard", "0",
                   "--suffix", "", "-o", str(destination)]
        print(f"Running {name} on {len(cases)} images", flush=True)
        start = time.perf_counter()
        with (output / f"{name}.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        elapsed = time.perf_counter() - start
        (output / f"{name}.seconds").write_text(f"{elapsed:.3f}\n")
        print(f"{name} completed in {elapsed:.1f} s", flush=True)

    available = [b for b in BACKENDS if (output / f"{b}.seconds").exists()]
    with (output / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["region", "noise_sd_8bit", *(b + "_db" for b in available)])
        for path in cases:
            label, noise = path.stem.rsplit("_noise", 1)
            target = chart() if label == "chart" else enhance.load_image(dataset / "reference" / f"{label}.png").rgb
            results = [enhance.load_image(output / b / path.name).rgb for b in available]
            if any(r.shape != target.shape for r in results):
                raise ValueError(f"Unexpected output size for {path.name}")
            for region, crop in regions(label):
                writer.writerow([region, noise, *(f"{score(target[crop], r[crop]):.3f}" for r in results)])

    with (output / "scores.csv").open(newline="") as stream:
        rows = list(csv.reader(stream))[1:]
    data = {
        "dataset": quote(Path(os.path.relpath(dataset, output)).as_posix()) + "/",
        "scenes": sorted({path.stem.rsplit("_noise", 1)[0] for path in cases}),
        "noise": sorted({int(row[1]) for row in rows}),
        "rows": rows,
        "times": {b: float((output / f"{b}.seconds").read_text()) for b in available},
    }
    template = Path(__file__).with_name("backend_report.html").read_text()
    encoded = json.dumps(data).replace("<", r"\u003c")
    (output / "index.html").write_text(template.replace("__DATA__", encoded))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--backends", choices=BACKENDS, nargs="+", default=BACKENDS)
    parser.add_argument("-o", type=Path)
    args = parser.parse_args()
    benchmark(args.dataset, args.o or args.dataset / "backends", args.device, args.backends)
