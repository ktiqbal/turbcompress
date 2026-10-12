#!/usr/bin/env bash
# End-to-end demo: generate synthetic fields, round-trip them through each codec
# with the batch commands, then run the structure-vs-chaos benchmark.
# Writes only under demo/data and demo/out (demo/out is replaced on each run).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
py="$root/.venv/bin/python"
tc="$root/.venv/bin/turbcompress"
if [[ ! -x "$tc" ]]; then
    echo "error: $tc not found; install the package into $root/.venv first (see README.md)" >&2
    exit 1
fi

data="$here/data"
out="$here/out"
rm -rf "$out"

echo "== generating fields in $data"
"$py" "$here/gen_fields.py"
"$py" "$here/gen_chaotic_field.py"

shape=(--shape 64 64 64 --dtype float64 --order C)
for codec in zfp sz3; do
    case "$codec" in
        zfp) mode=fixed_accuracy ;;
        sz3) mode=abs ;;
    esac
    echo
    echo "== $codec ($mode, absolute error 1e-3)"
    "$tc" batch-compress "$data" "$out/$codec" --codec "$codec" --mode "$mode" --param 1e-3 \
        "${shape[@]}" --limit all --compute-error
    "$tc" batch-decompress "$out/$codec" --limit all
    "$tc" info "$out/$codec/phi_fld_0000.bin.$codec"
    "$tc" verify "$data/phi_fld_0000.bin" --codec "$codec" --mode "$mode" --param 1e-3 \
        "${shape[@]}" --threshold 1e-3
done

echo
echo "== benchmark"
"$tc" benchmark "$root/benchmarks/configs/structure_vs_chaos.toml" --out "$out/benchmark"
