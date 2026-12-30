#!/usr/bin/env bash
# Run from a checkout. Repeating the same command resumes completed points.
set -euo pipefail
cd "$(dirname "$0")"
if (( $# < 1 || $# > 2 )); then
    echo "usage: bash cache_line_board.sh results-directory [smoke|scan|acu-smoke]" >&2
    exit 2
fi
out=$1
mode=${2:-scan}
case "$mode" in
    smoke|scan|acu-smoke) ;;
    *) echo "invalid mode $mode" >&2; exit 2 ;;
esac
mkdir -p "$out"
python3 -m unittest -v test_cache_line
if [[ ! -f "$out/build/build.json" ]]; then
    python3 cache_line.py build "$out/build"
fi
one() {
    local dir=$1
    shift
    local flag=()
    if [[ -f "$out/$dir/plan.json" ]]; then flag=(--resume); fi
    python3 cache_line.py run "$out/$dir" --build "$out/build" "${flag[@]}" "$@"
}
for level in kvd l15 llc; do
    if [[ "$mode" == acu-smoke ]]; then
        one "acu-$level" --level "$level" --suite smoke --acu
    else
        one "smoke-$level" --level "$level" --suite smoke
    fi
done
if [[ "$mode" == scan ]]; then
    for seed in 17 947; do
        offset=0
        if [[ "$seed" == 947 ]]; then offset=64; fi
        for level in kvd l15 llc; do
            one "capacity-$level-$seed" --level "$level" --suite capacity --seed "$seed" --offset "$offset"
            one "evict-$level-$seed" --level "$level" --suite evict --seed "$seed"
        done
    done
fi
echo "Completed $mode. See points.csv, capacity.csv, eviction.csv and coverage.json under $out."
