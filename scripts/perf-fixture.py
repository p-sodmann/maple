#!/usr/bin/env python3
"""Generate a fresh Linux UI benchmark fixture with Python 3.9+ and Pillow 9.1+.

    fixture=$(python3 scripts/perf-fixture.py) || exit 1
    XDG_CONFIG_HOME="$fixture/config" XDG_DATA_HOME="$fixture/data" \
      XDG_CACHE_HOME="$fixture/cache" MAPLE_PERF=1 target/release/maple

Under Import, select Pictures Library (the fixture's source directory).
Each run leaves a new private temporary directory for inspection. Allow
about 900 MiB for the defaults, plus 300 MiB for the copies and space for caches.
"""

import argparse
import os
import random
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image


def populate(directory: Path, count: int, prefix: str, day: int) -> None:
    directory.mkdir(parents=True)
    rng = random.Random(day)
    start = datetime(2026, 1, day, 12, tzinfo=timezone.utc)
    for index in range(count):
        # Distinct textured JPEGs exercise hashing and full image decoding.
        texture = Image.frombytes("RGB", (400, 266), rng.randbytes(400 * 266 * 3))
        image = texture.resize((1600, 1064), Image.Resampling.BILINEAR)
        taken = start + timedelta(seconds=index * 10)
        exif = Image.Exif()
        exif[0x0132] = taken.strftime("%Y:%m:%d %H:%M:%S")
        path = directory / f"{prefix}_{index:06d}.jpg"
        image.save(path, quality=85, exif=exif)
        os.utime(path, (taken.timestamp(), taken.timestamp()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=int, default=1000)
    parser.add_argument("--source", type=int, default=500)
    args = parser.parse_args()
    if args.library < 0 or args.source < 0:
        parser.error("photo counts must be nonnegative")

    root = Path(tempfile.mkdtemp(prefix="maple-perf-")).resolve()
    config = root / "config"
    populate(config / "maple" / "photos", args.library, "LIB", 1)
    populate(root / "source", args.source, "CARD", 2)
    (config / "user-dirs.dirs").write_text(f'XDG_PICTURES_DIR="{root}/source"\n')
    print(root)


if __name__ == "__main__":
    main()
