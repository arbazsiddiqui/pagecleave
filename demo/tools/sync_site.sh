#!/bin/sh
# Copy the demo into the website's public folder (site/public/pagecleave-demo/). Copies only; nothing is deployed.
set -e
SRC="$(cd "$(dirname "$0")/.." && pwd)"
DST="/Users/arbaz/aiResearch/self branding/site/public/pagecleave-demo"
mkdir -p "$DST"
rsync -a --delete --exclude tools/ --exclude screens/ --exclude PARITY.md --exclude index.html --exclude .DS_Store \
  "$SRC/" "$DST/"
du -sh "$DST"
