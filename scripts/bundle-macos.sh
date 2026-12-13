#!/usr/bin/env bash
# Build Maple in release mode and wrap it in a macOS .app bundle.
#
#   ./scripts/bundle-macos.sh                      # build + install to /Applications/Maple.app
#   ./scripts/bundle-macos.sh --out target/bundle  # build into another directory instead
#   ./scripts/bundle-macos.sh -- --features gpu --no-default-features   # extra cargo args
#
# The CPU build links onnxruntime statically, so the binary is self-contained
# and the bundle is just the binary plus an Info.plist. A GPU build loads
# onnxruntime at runtime instead and needs the dylib supplied separately (see
# CLAUDE.md).
#
# The enhancement scripts (scripts/enhance, files git does not ignore: no venv, no
# models) go into Contents/Resources/enhance. Maple never runs them from there:
# the bundle is signed and read-only, so Export points the user at
# Resources/enhance/install.sh, which copies them into the config dir and
# builds the Python environment there.
#
# The Auto adjustment's model is not bundled either: Resources/adaint/fetch_model.py
# (standard library only, so it runs from the read-only bundle) downloads it into
# the config dir the first time Auto is clicked.
#
# Settings and the library live in the config dir, not inside the bundle, so
# re-running this replaces the app without touching any data.
#
# Signing is ad-hoc (`codesign -s -`): enough for Apple Silicon to launch it on
# this machine. Handing it to someone else needs a Developer ID signature and
# notarization.
set -euo pipefail

cd "$(dirname "$0")/.."

OUT_DIR=/Applications
CARGO_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT_DIR="$2"; shift 2 ;;
    --) shift; CARGO_ARGS=("$@"); break ;;
    -h|--help) sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ "$(uname)" != Darwin ]]; then
  echo "this script builds a macOS .app; run it on macOS" >&2
  exit 1
fi

# Version from [workspace.package] in the root Cargo.toml.
VERSION=$(awk '
  /^\[workspace\.package\]/ { inpkg = 1; next }
  /^\[/                     { inpkg = 0 }
  inpkg && /^version[[:space:]]*=/ { gsub(/.*=[[:space:]]*"|".*/, ""); print; exit }
' Cargo.toml)
[[ -n "$VERSION" ]] || { echo "could not read version from Cargo.toml" >&2; exit 1; }

echo "==> building maple $VERSION (release)"
cargo build --release -p maple ${CARGO_ARGS[@]+"${CARGO_ARGS[@]}"}

BIN=target/release/maple
APP="$OUT_DIR/Maple.app"
STAGE=$(mktemp -d "${TMPDIR:-/tmp}/maple-bundle.XXXXXX")
trap 'rm -rf "$STAGE"' EXIT

# Assemble in a scratch dir and swap it in at the end, so a failed run never
# leaves a half-written app in /Applications.
S="$STAGE/Maple.app"
mkdir -p "$S/Contents/MacOS" "$S/Contents/Resources"
cp "$BIN" "$S/Contents/MacOS/maple"

# Enhancement scripts: tracked files only, minus tests and the tuning pages.
mkdir -p "$S/Contents/Resources/enhance"
git ls-files -z --cached --others --exclude-standard scripts/enhance \
  | while IFS= read -r -d '' f; do
      case "$f" in */test_*|*.html) continue ;; esac
      rel="${f#scripts/enhance/}"
      mkdir -p "$S/Contents/Resources/enhance/$(dirname "$rel")"
      cp -p "$f" "$S/Contents/Resources/enhance/$rel"
    done
chmod +x "$S/Contents/Resources/enhance/install.sh"

# The Auto model's fetcher (maple-ui/src/export/auto_model.rs looks here).
mkdir -p "$S/Contents/Resources/adaint"
cp -p scripts/adaint/fetch_model.py "$S/Contents/Resources/adaint/"

ICON_KEY=""
if [[ -f assets/Maple.icns ]]; then
  cp assets/Maple.icns "$S/Contents/Resources/Maple.icns"
  ICON_KEY="  <key>CFBundleIconFile</key><string>Maple</string>"
fi

cat > "$S/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Maple</string>
  <key>CFBundleDisplayName</key><string>Maple</string>
  <key>CFBundleIdentifier</key><string>app.maple.Maple</string>
  <key>CFBundleExecutable</key><string>maple</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.photography</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSLocalNetworkUsageDescription</key><string>Maple syncs your photo library with your other devices on this network.</string>
  <key>NSBonjourServices</key><array><string>_maple-sync._tcp</string></array>
$ICON_KEY
</dict></plist>
EOF

plutil -lint -s "$S/Contents/Info.plist"
codesign --force --deep -s - "$S"

mkdir -p "$OUT_DIR"
if pgrep -xq maple; then
  echo "note: maple is running — quit it before launching the new build" >&2
fi
rm -rf "$APP"
mv "$S" "$APP"

echo "==> installed $APP"
