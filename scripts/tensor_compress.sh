#!/usr/bin/env bash
# Compress every time step of a polymer stress / conformation tensor with tensor-compress.
set -uo pipefail

usage="usage: $0 DATA_DIR OUT_DIR [--dry-run]
  DATA_DIR  directory holding the tensor component files
  OUT_DIR   where OUT_DIR/<name>_<step>.* go
  --dry-run only print each step's plan; nothing is read or written"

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

# --- settings: edit for your data ---------------------------------------------------------
name=tensor
# One file per time step is globbed to list the steps; step_of extracts the step from its name.
step_files='xx_fld_*.bin'
step_of() { local b="${1##*/}"; b="${b#xx_fld_}"; echo "${b%.bin}"; }
# comp_args STEP sets `comps` to the --comp options of that step. Components are never
# inferred: list every component that is on disk, and only those.
comp_args() {
    comps=()
    local c
    for c in xx yy zz yz; do
        comps+=(--comp "$c=$data/${c}_fld_$1.bin")
    done
}
layout=()
# All six packed in one file per step (array index after the colon), e.g.:
#   step_files='fls*'; step_of() { local b="${1##*/}"; echo "${b#fls}"; }
#   comp_args() { local f="$data/fls$1"; comps=(--comp "xx=$f:0" --comp "xy=$f:1" --comp "xz=$f:2"
#                 --comp "yy=$f:3" --comp "yz=$f:4" --comp "zz=$f:5"); }
#   layout=(--arrays-per-file 7 --trailer-bytes 24)
settings=(--input conformation --model fene-p --L2 3600 --shape 288 576 240 --dtype float64 --order F)
# for stress input instead: settings=(--model fene-p --L2 3600 --modulus G ...)
compression=(--tol 1e-3 --codec sz3 --verify)
# --------------------------------------------------------------------------------------------

shopt -s nullglob
files=("$data"/$step_files)
if [[ ${#files[@]} -eq 0 ]]; then
    echo "no files match $data/$step_files" >&2
    exit 1
fi
failed=()
for f in "${files[@]}"; do
    step="$(step_of "$f")"
    comp_args "$step"
    echo "=== step $step"
    "$tc" tensor-compress "$out/${name}_$step" "${comps[@]}" "${layout[@]}" "${settings[@]}" \
        "${compression[@]}" "${dry_run[@]}" || failed+=("$step")
done
echo "${#files[@]} step(s), ${#failed[@]} failed${failed[*]:+: ${failed[*]}}"
[[ ${#failed[@]} -eq 0 ]]
