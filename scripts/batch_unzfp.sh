#!/usr/bin/env bash
# Decompress zfp-compressed DNS field files back to raw binary in batch mode.
set -euo pipefail

usage="usage: $0 INPUT_DIR OUTPUT_DIR [--dry-run]
  INPUT_DIR   directory holding the *_fld_*.bin.zfp files and their .meta.json sidecars
  OUTPUT_DIR  where decompressed raw files go (keep it away from the original fields)
  --dry-run   only list what would be decompressed"

dry_run=()
if [[ $# -eq 3 && $3 == --dry-run ]]; then
    dry_run=(--dry-run)
elif [[ $# -ne 2 ]]; then
    echo "$usage" >&2
    exit 2
fi
data="$1"
out="$2"

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
tc="$root/.venv/bin/turbcompress"

pattern='*_fld_*.bin.zfp'
limit='all'                 # number of files, or "all"
workers=4

"$tc" batch-decompress "$data" "$out" \
    --pattern "$pattern" --limit "$limit" --workers "$workers" \
    "${dry_run[@]}"
