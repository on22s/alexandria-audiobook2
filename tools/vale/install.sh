#!/usr/bin/env bash
# Install the pinned Vale release and markdown-it-py wheels for tools/vale/check.sh.
# Targets:
#   $AA2_VALE_HOME/<version>/vale
#   $AA2_VALE_HOME/python/<wheel>
# Default AA2_VALE_HOME: ${XDG_CACHE_HOME:-~/.cache}/aa2-vale.
# Every download and the vale binary inside the archive are checked against
# sha256 values written here (check.py pins the same hashes), not ones fetched
# alongside them. An installed file is reused only when its sha256 matches.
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
MARKDOWN_IT_WHEEL=markdown_it_py-4.4.0-py3-none-any.whl
MARKDOWN_IT_URL=https://files.pythonhosted.org/packages/18/9e/fe8e0e95757f448e97099819bdfcd0efeea28b85abb4944c13fa9165fe16/$MARKDOWN_IT_WHEEL
MARKDOWN_IT_SHA256=54aabf22be5c222fb6267aa11bed4c616658c7cee1ba0dc9bd87a1e3258395ad
MDURL_WHEEL=mdurl-0.1.2-py3-none-any.whl
MDURL_URL=https://files.pythonhosted.org/packages/b3/38/89ba8ad64ae25be8de66a6d463314cf1eb366222074cfda9ee839c56a4b4/$MDURL_WHEEL
MDURL_SHA256=84008a41e51615a49fc9966191ff91509e3c40b939176e643fd50a5c2196b8f8

HOME_DIR=${AA2_VALE_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/aa2-vale}
DEST=$HOME_DIR/$VERSION
PY_DEST=$HOME_DIR/python
WORK=
cleanup() {
  if [ -n "$WORK" ]; then
    rm -rf "$WORK"
  fi
}
trap cleanup EXIT
ensure_work() {
  if [ -z "$WORK" ]; then
    mkdir -p "$HOME_DIR"
    WORK=$(mktemp -d "$HOME_DIR/.install.XXXXXX")
  fi
}

if [ -f "$DEST/vale" ] && echo "$BIN_SHA256  $DEST/vale" | sha256sum -c --quiet - >/dev/null 2>&1; then
  echo "Vale $VERSION already installed: $DEST/vale"
else
  ensure_work
  curl -fsSL -o "$WORK/$ASSET" "https://github.com/errata-ai/vale/releases/download/v$VERSION/$ASSET"
  echo "$SHA256  $WORK/$ASSET" | sha256sum -c --quiet -
  tar -xzf "$WORK/$ASSET" -C "$WORK" vale
  echo "$BIN_SHA256  $WORK/vale" | sha256sum -c --quiet -
  mkdir -p "$DEST"
  mv -f "$WORK/vale" "$DEST/vale.new"
  mv -f "$DEST/vale.new" "$DEST/vale"
  echo "Installed Vale $VERSION: $DEST/vale"
fi

install_wheel() {
  local wheel=$1 url=$2 sha=$3
  if [ -f "$PY_DEST/$wheel" ] && echo "$sha  $PY_DEST/$wheel" | sha256sum -c --quiet - >/dev/null 2>&1; then
    echo "$wheel already installed: $PY_DEST/$wheel"
    return 0
  fi
  ensure_work
  curl -fsSL -o "$WORK/$wheel" "$url"
  echo "$sha  $WORK/$wheel" | sha256sum -c --quiet -
  mkdir -p "$PY_DEST"
  mv -f "$WORK/$wheel" "$PY_DEST/$wheel.new"
  mv -f "$PY_DEST/$wheel.new" "$PY_DEST/$wheel"
  echo "Installed $wheel: $PY_DEST/$wheel"
}

install_wheel "$MARKDOWN_IT_WHEEL" "$MARKDOWN_IT_URL" "$MARKDOWN_IT_SHA256"
install_wheel "$MDURL_WHEEL" "$MDURL_URL" "$MDURL_SHA256"
