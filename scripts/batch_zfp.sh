#!/usr/bin/env bash
# Compress DNS field files with zfp in batch mode.
set -euo pipefail

usage="usage: $0 INPUT_DIR OUTPUT_DIR [--dry-run]
  INPUT_DIR   directory holding the *_fld_*.bin files
  OUTPUT_DIR  where compressed files go (keep it outside INPUT_DIR)
  --dry-run   only list what would be compressed"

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

shape=(512 256 360)
dtype=float32
order=F
mode=fixed_accuracy
param=1e-3
pattern='*_fld_*.bin'
limit='all'                 # number of files, or "all"
workers=4

"$tc" batch-compress "$data" "$out" \
    --codec zfp --mode "$mode" --param "$param" \
    --shape "${shape[@]}" --dtype "$dtype" --order "$order" \
    --pattern "$pattern" --limit "$limit" --workers "$workers" \
    --compute-error \
    "${dry_run[@]}"
