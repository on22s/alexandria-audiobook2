#!/usr/bin/env bash
# Install the pinned Vale release for tools/vale/check.sh.
# Target: $AA2_VALE_HOME/<version>/vale, default ${XDG_CACHE_HOME:-~/.cache}/aa2-vale.
# The download and the vale binary inside it are checked against sha256 values
# written here (check.py pins the same binary hashes), not ones fetched
# alongside it. An installed binary is reused only when its sha256 matches.
# Nothing is installed into app/env, and the check itself needs no network
# once this has run.
set -euo pipefail
VERSION=3.32.0
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) ASSET=vale_${VERSION}_Linux_64-bit.tar.gz
                SHA256=2ef171fe912ba94b3d0c41460920140484704c78d5fcb21207b7279938124252
                BIN_SHA256=a7a624e4d1716d83530ebfedc1e954730be3c3ab3505f52258a0d18a6acf3b59 ;;
  Linux-aarch64|Linux-arm64) ASSET=vale_${VERSION}_Linux_arm64.tar.gz
                SHA256=5c51964e2cdac552a960603a66f08a9bc117843761dbafc579aa701390bfe7f3
                BIN_SHA256=9e5873e7cd8adf96a2f1454a7a99691fe2dc787dba7f7dd622a6e0bab4bf43a2 ;;
  *) echo "install.sh: no pinned Vale build for $(uname -s)-$(uname -m)" >&2; exit 2 ;;
esac
HOME_DIR=${AA2_VALE_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/aa2-vale}
DEST=$HOME_DIR/$VERSION
if [ -f "$DEST/vale" ] && echo "$BIN_SHA256  $DEST/vale" | sha256sum -c --quiet - >/dev/null 2>&1; then
  echo "Vale $VERSION already installed: $DEST/vale"
  exit 0
fi
mkdir -p "$HOME_DIR"
WORK=$(mktemp -d "$HOME_DIR/.install.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
curl -fsSL -o "$WORK/$ASSET" "https://github.com/errata-ai/vale/releases/download/v$VERSION/$ASSET"
echo "$SHA256  $WORK/$ASSET" | sha256sum -c --quiet -
tar -xzf "$WORK/$ASSET" -C "$WORK" vale
echo "$BIN_SHA256  $WORK/vale" | sha256sum -c --quiet -
mkdir -p "$DEST"
mv -f "$WORK/vale" "$DEST/vale.new"
mv -f "$DEST/vale.new" "$DEST/vale"
echo "Installed Vale $VERSION: $DEST/vale"
