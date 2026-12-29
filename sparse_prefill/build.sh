#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=${1:?Usage: bash build.sh OUTPUT_DIRECTORY}
mkdir -p "$dir"
dir=$(cd "$dir" && pwd)
cd "$dir"
command -v hgcc
command -v hgobjdump
hgcc --version | tee compiler.txt
echo "4be7884b2276ae0bec0351709afcd0842a68544953754e9b73e6bf0bb3c23aa1  $here/headers.zip" | sha256sum -c -
python3 -m zipfile -e "$here/headers.zip" deps
sed -n '/^struct WipcParams {/,/^};/p' deps/flash/ppu/prefill/sparse/sparse_prefill_wipc.cuh > deps/shim/params_host.inc
test -s deps/shim/params_host.inc
opts=(-arch=ppu_15 -O3 -std=c++17 -DNDEBUG -D_USE_MATH_DEFINES
  --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math --resource-usage
  -DUSE_PPU -DUSE_AIU=1 -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0
  -DFLASH_MLA_C_ENABLE_DECODE_SPARSE -DFLASH_MLA_STANDALONE_BUILD -DUSE_TS
  -mllvm -ppu-sink-matrix-addr=true
  -mllvm -ppu-max-alloca-byte-size=320 -mllvm -ppu-sink-async-addr=true
  -mllvm -ppu-sink-load-addr=true -mllvm -ppu-sink-store-addr=true
  -mllvm -ppu-alloca-half-ldst-simplify=true -mllvm -ppu-force-warpage=true
  -mllvm -ppu-force-vregrr=true
  -Ideps/shim -Ideps/flash -Ideps/act -Ideps/flash/api -Ideps/flash/kerutils/include
  -Ideps/flash/ppu -Ideps/flash/ppu/prefill)
build_kernel() {
  local name=$1 regs=$2
  shift 2
  local cmd=(hgcc "${opts[@]}" -mllvm "-ppu-max-vreg-count=$regs" "$@"
             -Xcompiler -fPIC -shared "$here/launch.cu" -o "$name.so")
  printf '%q ' "${cmd[@]}" > "$name.command.txt"
  "${cmd[@]}" >"$name.build.log" 2>&1 || { tail -60 "$name.build.log" >&2; exit 1; }
  hgobjdump --dump-resource-usage=all "$name.so" > "$name.res"
  hgobjdump --dump-isa "$name.so" > "$name.pasm"
}
build_kernel onebank 192
build_kernel carry 240 -DBUILD_CARRY
python3 "$here/audit.py" "$dir"
