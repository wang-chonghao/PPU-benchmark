#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
hgcc --version | tee build/version.txt
hgcc -O3 -std=c++17 -arch=ppu_15 -x hg gather.cu -o build/gather
hgobjdump --dump-isa build/gather >build/pasm.txt
hgobjdump --dump-resource-usage=all build/gather >build/resource.txt
grep -E 'layout_gather|vreg_number|STACK SIZE' build/resource.txt
