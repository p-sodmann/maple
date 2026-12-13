#!/usr/bin/env bash
# Install Maple's local AI enhancement (denoise, JPEG repair, super-resolution)
# where Maple looks for it, and set up its Python environment.
#
#   install.sh                 # into Maple's settings folder (see below)
#   install.sh <dir>           # somewhere else (then set MAPLE_ENHANCE_DIR=<dir>)
#   install.sh --seedvr2       # also set up SeedVR2 (Linux/Windows with CUDA only)
#
# A Maple.app bundle ships these scripts read-only in
# Contents/Resources/enhance; the environment and the model weights (several
# GB, downloaded on first use) cannot live inside a signed app, so this copies
# the scripts out to:
#   macOS   ~/Library/Application Support/maple/enhance
#   Linux   ${XDG_CONFIG_HOME:-~/.config}/maple/enhance
# Run from a source checkout it installs in place instead (scripts/enhance).
#
# Needs uv (https://docs.astral.sh/uv/): curl -LsSf https://astral.sh/uv/install.sh | sh
# Re-running updates the scripts and the environment; models are kept.
set -euo pipefail

SRC="$(cd "$(dirname "$0")" && pwd)"
SEEDVR2=0
DEST=""
CUSTOM=0
for arg in "$@"; do
  case "$arg" in
    --seedvr2) SEEDVR2=1 ;;
    -h|--help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "unknown option: $arg" >&2; exit 2 ;;
    *) DEST="$arg"; CUSTOM=1 ;;
  esac
done

if [[ -z "$DEST" ]]; then
  if [[ -d "$SRC/../../.git" || -f "$SRC/../../Cargo.toml" ]]; then
    DEST="$SRC"   # a source checkout: Maple finds scripts/enhance itself
  elif [[ "$(uname)" == Darwin ]]; then
    DEST="$HOME/Library/Application Support/maple/enhance"
  else
    DEST="${XDG_CONFIG_HOME:-$HOME/.config}/maple/enhance"
  fi
fi

command -v uv >/dev/null 2>&1 || {
  echo "uv is needed to install the Python environment:" >&2
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
}

mkdir -p "$DEST"
DEST="$(cd "$DEST" && pwd)"
if [[ "$DEST" != "$SRC" ]]; then
  echo "==> copying the enhancement scripts to $DEST"
  # Scripts and the lock file only; an existing .venv and models/ stay.
  for f in "$SRC"/*.py "$SRC"/*.sh "$SRC"/pyproject.toml "$SRC"/uv.lock "$SRC"/.python-version "$SRC"/BACKENDS.md; do
    [[ -e "$f" ]] && cp "$f" "$DEST/"
  done
  chmod +x "$DEST"/*.sh
fi

cd "$DEST"
echo "==> setting up the Python environment (several GB the first time)"
uv sync --locked --extra all --extra kandinsky

if [[ "$SEEDVR2" == 1 ]]; then
  if [[ "$(uname)" == Darwin ]]; then
    echo "note: SeedVR2's setup needs CUDA and is not supported on macOS; skipped" >&2
  else
    echo "==> setting up SeedVR2"
    ./setup_seedvr2.sh
  fi
fi

echo
echo "Installed in $DEST"
echo "Model weights download into $DEST/models the first time an export needs them."
if [[ "$CUSTOM" == 1 ]]; then
  echo "This is not a folder Maple searches by default: start Maple with MAPLE_ENHANCE_DIR=\"$DEST\"."
fi
