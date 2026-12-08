#!/usr/bin/env bash
# Create .venv, install turbcompress into it, and set up run/ with copies of the example
# driver scripts. Safe to re-run: existing files in run/ are never overwritten.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
extras="${1:-all,dev}"

[[ -d "$root/.venv" ]] || python3 -m venv "$root/.venv"
"$root/.venv/bin/pip" install -e "$root[$extras]"

mkdir -p "$root/run"
for f in "$root"/scripts/*.sh; do
    dest="$root/run/$(basename "$f")"
    [[ -e "$dest" ]] || install -m 755 "$f" "$dest"
done
echo "driver scripts are in $root/run/ (untracked); edit them there"
