#!/usr/bin/env bash
# Run from PPU-benchmark root in the same model_suite container.
set -euo pipefail
build=$(realpath "${1:?Usage: bash profile_sparse.sh BUILD_DIR LOGICAL_DEVICE NEW_OUTPUT_DIR [ROWS] [REPS]}")
dev=${2:?logical device used by board.sh}
out=${3:?fresh output directory}
rows=${4:-1024}
reps=${5:-2}
[[ $dev =~ ^[0-9]+$ && $rows =~ ^(128|1024)$ && $reps =~ ^[1-9][0-9]*$ ]]
test -f sparse_prefill/bench.py
test -f "$build/audit.json"
if [[ -d /usr/local/PPU_SDK/bin ]]; then
  export PATH="/usr/local/PPU_SDK/bin:$PATH"
  export LD_LIBRARY_PATH="/usr/local/PPU_SDK/lib:${LD_LIBRARY_PATH:-}"
fi
export PYTHONDONTWRITEBYTECODE=1 SGLANG_ENABLE_JIT_DEEPGEMM=1 SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
command -v acu
mkdir -- "$out"
out=$(realpath "$out")
acu --version > "$out/acu-version.txt"
cat > "$out/profile_one.py" <<'PY'
import sys,json
from pathlib import Path
sys.path.insert(0, str(Path("sparse_prefill").resolve()))
from bench import torch,case_for,SEED,operators,inspect,bind,validate_inputs,catalog,importlib
build=Path(sys.argv[1])
device=torch.device("cuda",int(sys.argv[2]))
rows=int(sys.argv[3])
name=sys.argv[4]
cuda=torch.cuda
cuda.set_device(device)
c=case_for(rows)
m=importlib.import_module(c['entry'].split(':')[0])
if catalog.sha(Path(m.__file__).read_bytes())!=c['source_sha256']:
    raise ValueError("wrong SGLang entry")
ev=inspect(build)
if any(s['mismatches'] for s in ev.values()) or ev!=json.loads((build/'audit.json').read_text()):
    raise ValueError("unexpected build or PASM")
print("PROFILE",c['id'],name,device,SEED,ev,flush=True)
with torch.inference_mode():
    x,official=operators.prepare(c,device,SEED)
    validate_inputs(x,rows,device)
    stream=cuda.Stream(device=device)
    out=(torch.empty_like(x['q']), *(torch.empty((rows,128),device=device,dtype=torch.float32) for _ in range(2)))
    cuda.synchronize()
    with cuda.stream(stream):
        if name=='official':
            fn=official
        else:
            kernel,kib={'onebank':('onebank',88),'onebank160':('onebank',160),'carry':('carry',120)}[name]
            fn,res=bind(build/(kernel+'.so'),x,rows,c['params']['scale'],stream,kib,out)
            print("Dynamic TSM KiB, max CTAs/CU:",kib,res,flush=True)
        for _ in range(20):
            result=fn()
        cuda.synchronize()
        rt=cuda.cudart()
        cuda.check_error(rt.cudaProfilerStart())
        try:
            result=fn()
            cuda.synchronize()
        finally:
            cuda.check_error(rt.cudaProfilerStop())
PY
for ((i=1;i<=reps;i++)); do
  cases=(onebank carry onebank160 official)
  if (( i % 2 == 0 )); then cases=(official onebank160 carry onebank); fi
  for case_name in "${cases[@]}"; do
    base="$out/q${rows}_${case_name}_$i"
    echo "Collecting $base"
    acu --clock-control none --cache-control none --profile-from-start off --set=full \
      --target-processes all -o "$base" python3 -u "$out/profile_one.py" \
      "$build" "$dev" "$rows" "$case_name" 2>&1 | tee "$base.log"
    acu -i "$base.acurep" --page raw --csv --csv-file "$base.csv" 2>&1 | tee "$base.export.log"
  done
done
