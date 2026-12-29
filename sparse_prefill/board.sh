#!/usr/bin/env bash
# Inside the same container as model_suite. Do not change device visibility or clocks.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${1:?Usage: bash sparse_prefill/board.sh NEW_OUTPUT_DIR [LOGICAL_DEVICE=0] [graph|event]}
dev=${2:-0}
timing=${3:-graph}
[[ $# -le 3 && "$dev" =~ ^[0-9]+$ && "$timing" =~ ^(graph|event)$ ]] || exit 2
mkdir -- "$root"
export PYTHONDONTWRITEBYTECODE=1
export SGLANG_ENABLE_JIT_DEEPGEMM=1 SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
if [[ -d /usr/local/PPU_SDK/bin ]]; then
  export PATH="/usr/local/PPU_SDK/bin:$PATH"
  export LD_LIBRARY_PATH="/usr/local/PPU_SDK/lib:${LD_LIBRARY_PATH:-}"
fi
if command -v ppu-smi >/dev/null; then
  ppu-smi -q > "$root/board-before.txt" || true
fi
bash "$here/build.sh" "$root/build" 2>&1 | tee "$root/compile.txt"
status=0
for q in 128 1024; do
  python3 -u "$here/bench.py" --device "$dev" --rows "$q" --timing "$timing" \
    --build "$root/build" --out "$root/q$q.json" 2>&1 | tee "$root/q$q.log" || status=1
done
if command -v ppu-smi >/dev/null; then
  ppu-smi -q > "$root/board-after.txt" || true
fi
exit "$status"
