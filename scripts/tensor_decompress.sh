#!/usr/bin/env bash
# Decompress every tensor group (*.tensor.json) in a directory with tensor-decompress.
set -uo pipefail

usage="usage: $0 IN_DIR OUT_DIR [--output stress|conformation]
  IN_DIR    directory holding <name>_<step>.tensor.json and its field files
  OUT_DIR   where <name>_<step>.tau_<comp>.bin (or .C_<comp>.bin) go
  --output  quantity to write (default: the one that was compressed)"

if [[ $# -ne 2 && $# -ne 4 ]] || [[ $# -eq 4 && $3 != --output ]]; then
    echo "$usage" >&2
    exit 2
fi
in="$1"
out="$2"
shift 2

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
tc="$root/.venv/bin/turbcompress"

shopt -s nullglob
groups=("$in"/*.tensor.json)
if [[ ${#groups[@]} -eq 0 ]]; then
    echo "no *.tensor.json in $in" >&2
    exit 1
fi
failed=()
for g in "${groups[@]}"; do
    echo "=== $(basename "$g")"
    "$tc" tensor-decompress "$g" "$out" "$@" || failed+=("$(basename "$g")")
done
echo "${#groups[@]} group(s), ${#failed[@]} failed${failed[*]:+: ${failed[*]}}"
[[ ${#failed[@]} -eq 0 ]]
