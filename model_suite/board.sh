#!/usr/bin/env bash
# Run inside an allocated PPU container. Do not change clocks or device visibility.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 4 ]]; then
  echo "Usage: bash model_suite/board.sh OUTPUT PHYSICAL_SMI_ID [LOGICAL_DEVICE=0] [SHARD=0/1]" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
root=$1
smi=$2
dev=${3:-0}
shard=${4:-0/1}
[[ "$smi" =~ ^[0-9]+$ && "$dev" =~ ^[0-9]+$ && "$shard" =~ ^[0-9]+/[1-9][0-9]*$ ]] || exit 2
mkdir -p "$root"
export SGLANG_ENABLE_JIT_DEEPGEMM=1 SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export PYTHONDONTWRITEBYTECODE=1
stamp=$(date -u +%Y%m%dT%H%M%SZ)
log="$root/log-$stamp-$$"
mkdir "$log"
printf 'device=%s smi=%s shard=%s\n' "$dev" "$smi" "$shard" > "$log/assignment.txt"
ppu-smi -q > "$log/board.txt"
nvcc --version > "$log/sdk.txt" 2>&1 || true
python3 -m pip list --format=freeze --disable-pip-version-check > "$log/packages.txt" || true
python3 "$here/run.py" check --device "$dev" --export-sources "$log/sources" | tee "$log/check.txt"
ppu-smi dmon -i "$smi" -s pucv > "$log/clocks.log" 2>&1 &
mon=$!
trap 'kill "$mon" 2>/dev/null || true; wait "$mon" 2>/dev/null || true' EXIT
# Keep the smoke measurements isolated. Some devices do not implement all backends.
smoke=0
python3 -u "$here/run.py" run --device "$dev" --suite smoke --out "$root/smoke" --resume 2>&1 | tee "$log/smoke.txt" || smoke=$?
if [[ $smoke -ne 0 ]]; then
  python3 - "$root/smoke/summary.csv" <<'PY'
import csv,sys
with open(sys.argv[1],encoding="utf-8-sig") as f:
    rows=list(csv.DictReader(f))
if not any(r["status"]=="ok" for r in rows):
    sys.exit("No smoke case passed. Inspect logs first.")
print("Partial smoke failure. Failed entries remain visible in the full run.")
PY
fi
if ! kill -0 "$mon" 2>/dev/null; then
  echo "WARNING: missing clock trace, inspect $log/clocks.log" >&2
fi
python3 -u "$here/run.py" run --device "$dev" --suite full --shard "$shard" --out "$root/full" --resume 2>&1 | tee "$log/full.txt"
