#!/usr/bin/env bash
# Optional: SeedVR2 for `enhance.py --mode gen`, in its own uv venv
# (keeps its pinned deps away from the main environment).
set -euo pipefail
cd "$(dirname "$0")"

DIR=ComfyUI-SeedVR2_VideoUpscaler
[ -d "$DIR" ] || git clone --depth 1 https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler "$DIR"

uv venv "$DIR/.venv" --python 3.12
PY="$DIR/.venv/bin/python"
[ -x "$PY" ] || PY="$DIR/.venv/Scripts/python.exe"   # Git Bash on Windows

uv pip install --python "$PY" torch torchvision --index-url https://download.pytorch.org/whl/cu132
uv pip install --python "$PY" -r "$DIR/requirements.txt"

echo
echo "SeedVR2 ready. enhance.py finds $DIR/.venv automatically:"
echo "  uv run enhance.py IMG.jpg --mode gen"
echo "Model weights download on first run into $DIR/models/SEEDVR2."
