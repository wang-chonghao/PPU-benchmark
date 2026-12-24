#!/usr/bin/env bash
# V4 / V4.1 single-device retry. Keep the original full run intact.
set -euo pipefail
if (( $# < 1 || $# > 2 )); then
  echo "Usage: bash model_suite/retry18.sh NEW_OUTPUT_DIRECTORY [LOGICAL_DEVICE] | --list" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
out=$1
dev=${2:-0}
[[ "$dev" =~ ^[0-9]+$ ]] || { echo "Expected a logical device number" >&2; exit 2; }
export PYTHONDONTWRITEBYTECODE=1 SGLANG_ENABLE_JIT_DEEPGEMM=1 SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
args=()
for model in v4 v41; do
  for op in pre post; do
    for t in 1 32 256 1024; do args+=(--case "${model}__hc__${op}__t${t}"); done
  done
  args+=(--case "${model}__hidden__quant8__t1024")
done
if [[ "$out" == --list ]]; then
  exec python3 "$here/run.py" list --suite full "${args[@]}"
fi
if [[ -e "$out" || -L "$out" ]]; then echo "Choose a new output directory" >&2; exit 2; fi
python3 "$here/run.py" check --device "$dev"
exec python3 -u "$here/run.py" run --suite full --timing graph --device "$dev" --out "$out" "${args[@]}"
