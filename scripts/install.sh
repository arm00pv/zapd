#!/usr/bin/env sh
# One-command SHA-256-verified installer for ZapD (Linux x86-64 & macOS arm64).
set -eu

REPO="arm00pv/zapd"
VERSION="${ZAPD_VERSION:-latest}"
INSTALL_DIR="${ZAPD_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"
case "$OS-$ARCH" in
  Linux-x86_64)  TARGET="linux-x86_64" ;;
  Darwin-arm64)  TARGET="macos-arm64" ;;
  *) echo "Unsupported platform: $OS-$ARCH" >&2; exit 1 ;;
esac

if [ "$VERSION" = "latest" ]; then
  TAG="$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -n 1)"
else
  TAG="$VERSION"
fi

ARCHIVE="zapd-${TAG}-${TARGET}.tar.gz"
BASE="https://github.com/$REPO/releases/download/$TAG"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "Downloading $ARCHIVE ($TAG)..."
curl -fsSL "$BASE/$ARCHIVE" -o "$TMP/$ARCHIVE"
curl -fsSL "$BASE/SHA256SUMS.txt" -o "$TMP/SHA256SUMS.txt"

(
  cd "$TMP"
  grep "  $ARCHIVE\$" SHA256SUMS.txt > want.sha256
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c want.sha256
  else
    shasum -a 256 -c want.sha256
  fi
)

mkdir -p "$INSTALL_DIR"
tar -xzf "$TMP/$ARCHIVE" -C "$TMP"
cp "$TMP/zapd" "$INSTALL_DIR/zapd"
chmod +x "$INSTALL_DIR/zapd"
echo "[ok] Installed zapd ($TAG) to $INSTALL_DIR/zapd"
"$INSTALL_DIR/zapd" version
