"""Side-by-side: original | enhance.py auto_tone | AdaInt (Maple) 50% | AdaInt (Maple) 100%.

    .venv/bin/python compare.py <photo> <maple_adaint_100.png> <maple_adaint_50.png> <out.jpg>

The AdaInt columns are rendered by Maple itself
(`cargo run --release -p maple-export --example autotone`), so this compares
the shipped code, not the PyTorch reference. enhance.py's `auto_tone` runs
with the defaults Maple used to send it (wb 0.5, CLAHE clip 2.0, mix 0.4).
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "enhance"))
import enhance  # noqa: E402

EDGE = 900  # long edge of each panel


def panel(img: Image.Image, label: str) -> Image.Image:
    img = img.copy()
    img.thumbnail((EDGE, EDGE), Image.LANCZOS)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 12 + 8 * len(label), 26], fill=(0, 0, 0))
    d.text((6, 7), label, fill=(255, 255, 255))
    return img


def main(src, ada100, ada50, out):
    orig = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    rgb = np.asarray(orig, dtype=np.float32) / 255.0
    tone = enhance.auto_tone(rgb, 0.5, 2.0, 0.4)
    tone_img = Image.fromarray(np.clip(tone * 255 + 0.5, 0, 255).astype(np.uint8))
    panels = [
        panel(orig, "original"),
        panel(tone_img, "enhance.py auto_tone (WB+CLAHE)"),
        panel(Image.open(ada50).convert("RGB"), "AdaInt 50%"),
        panel(Image.open(ada100).convert("RGB"), "AdaInt 100%"),
    ]
    w, h = panels[0].size
    sheet = Image.new("RGB", (w * 2 + 6, h * 2 + 6), (30, 30, 30))
    for i, p in enumerate(panels):
        sheet.paste(p, ((i % 2) * (w + 6), (i // 2) * (h + 6)))
    sheet.save(out, quality=90)

    def stats(a):
        lum = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        return f"mean L {lum.mean():.3f}  p5 {np.percentile(lum, 5):.3f}  p95 {np.percentile(lum, 95):.3f}  RGB means {np.round(a.reshape(-1, 3).astype(np.float64).mean(0), 3)}"

    ada = np.asarray(Image.open(ada100).convert("RGB"), dtype=np.float32) / 255.0
    print(f"{Path(src).name}")
    print(f"  original   {stats(rgb)}")
    print(f"  auto_tone  {stats(tone)}")
    print(f"  AdaInt     {stats(ada)}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
