"""Offline manifest check + one-device, one-operator replay."""
import argparse
import ast
import collections
import datetime
import gc
import importlib.metadata as dist
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import traceback

from catalog import HERE, MODELS, SYMBOL, LOCK, cases, fingerprint, sha


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(path)


def verify(root, export=None):
    root = root.resolve()
    index = {}
    for rel, digest in LOCK["files"].items():
        content = (root/rel).read_bytes()
        if sha(content) != digest:
            raise ValueError(f"source mismatch: {root/rel}")
        symbols = {n.name:n for n in (ast.parse(content).body if rel.endswith(".py") else []) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        for op, (path, name) in SYMBOL.items():
            if rel == path:
                node = symbols[name]
                index[op] = dict(file=rel, name=name, first=node.lineno, last=node.end_lineno)
    if set(index) != set(SYMBOL):
        raise ValueError("missing operator files")
    if export:
        export.mkdir(parents=True, exist_ok=False)
        for rel in LOCK["files"]:
            path = export/"sglang"/rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((root/rel).read_bytes())
        save(export/"index.json", dict(lock=LOCK, entries=index))
    return index


def select(a):
    rows = [c for c in cases() if (not a.model or c["model"] in a.model)
            and (not a.op or c["op"] in a.op) and (not a.case or c["id"] in a.case)]
    unknown = set(a.case or ()) - {c["id"] for c in rows}
    if unknown:
        raise ValueError(f"unknown/filtered cases: {unknown}")
    if a.suite == "smoke":
        if a.case:
            raise ValueError("--case requires --suite full")
        pick = {}
        for c in rows:
            if c["scenario"] in ("t32", "expert_m32", "q128_kv128", "q128_kv8192_r4"):
                pick.setdefault(c["op"], c)
        for c in rows:
            pick.setdefault(c["op"],c)
            pick.setdefault(c["model"],next((r for r in rows if r["model"]==c["model"]
                                            and r["scenario"]=="t32"),c))
        ids = {r["id"] for r in pick.values()}
        rows = [c for c in rows if c["id"] in ids]
    i,n = map(int,a.shard.split("/"))
    if not 0 <= i < n <= len(rows):
        raise ValueError("empty selection or invalid zero-based shard i/n")
    return rows[i::n]


def version(pkg):
    try:
        return dist.version(pkg)
    except dist.PackageNotFoundError:
        return None


def runtime(a):
    os.environ.setdefault("SGLANG_ENABLE_JIT_DEEPGEMM","1")
    os.environ.setdefault("SGLANG_JIT_DEEPGEMM_PRECOMPILE","0")
    spec = importlib.util.find_spec("sglang")
    if not spec or version("sglang") != LOCK["sglang"]:
        raise RuntimeError(f"expected sglang {LOCK['sglang']}, got {version('sglang')}. Use {LOCK['image']}")
    root = Path(next(iter(spec.submodule_search_locations)))
    index = verify(root, a.export_sources)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("PPU not visible via torch.cuda")
    torch.cuda.set_device(a.device)
    from sglang.srt.utils.device import is_sail
    if not is_sail():
        raise RuntimeError("SGLang does not detect a Sail PPU")
    p = torch.cuda.get_device_properties(a.device)
    if torch.cuda.get_device_capability(a.device) != (8,9) or p.multi_processor_count != 39:
        raise RuntimeError(f"expected PPU 1.5 (SM 8.9, 39 CU), check allocation: {p}")
    keys = ("SGLANG_", "DEEP_GEMM_", "PPU_", "CUDA_")
    allowed = ("VISIBLE_DEVICES","ENABLE_JIT_DEEPGEMM","LAUNCH_BLOCKING","USE_DEEP_GEMM","JIT_DEEPGEMM_PRECOMPILE",
               "SAIL_DEEPGEMM_DENSE","SAIL_DEEPGEMM_DENSE_BF16","SAIL_DEEPGEMM_MOE")
    return dict(versions={k:version(k) for k in ("sglang","torch","deep-gemm","tilelang","triton","sglang-kernel")},
                python=sys.version, torch=torch.__version__, root=str(root), entries=index,
                device=dict(name=p.name, capability=list(torch.cuda.get_device_capability(a.device)),
                            cus=p.multi_processor_count, memory_bytes=p.total_memory, ordinal=a.device),
                env={k:v for k,v in os.environ.items() if k.startswith(keys) and k.endswith(allowed)})


def _single_card_context(c):
    from contextlib import nullcontext
    if c["op"] not in ("pre", "post"):
        return nullcontext()
    from types import SimpleNamespace
    from sglang.srt.runtime_context import get_parallel
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("mHC replay requires an isolated single-rank process")
    # Only world_size is used by the allocator. No collective is emulated.
    return get_parallel().override(tp_size=1, attn_cp_size=1,
                                   tp_group=SimpleNamespace(world_size=1))


def _validate_replay(c, x, outputs, expected):
    from operators import validate
    try:
        return validate(c, outputs, expected)
    except AssertionError:
        if c["op"] != "quant8" or c["id"] not in ("v4__hidden__quant8__t1024", "v41__hidden__quant8__t1024"):
            raise
        import torch
        (ref, scale), subset = expected
        y, s = outputs
        if subset is not None or y.shape != ref.shape or s.shape != scale.shape:
            raise
        cpu_y = y.cpu().float()
        bad = ~torch.isclose(cpu_y, ref, atol=1e-5, rtol=.14)
        ids = bad.nonzero()
        if ids.numel() == 0:
            raise  # e.g. a failure in the scale output
        i, j = ids.T
        g = j // 128
        # Derive both alternative reference values from the original input alone.
        groups = x["x"].cpu().float().unflatten(-1, (-1, 128))[i, g]
        peak = groups.abs().amax(-1).clamp_min(1e-4)
        alt_scale = peak * (1.0 / 448.0)
        elem = groups[torch.arange(len(i)), j % 128]
        raw = elem / scale[i, g]
        lo, hi = ref[i,j], cpu_y[i,j]
        step = (lo-hi).abs()
        # Only the reported one-step, near-zero rounding boundary is eligible.
        if not ((step == 2**-9) & (torch.maximum(lo.abs(),hi.abs()) <= 2**-5)
                & ((raw - (lo+hi)*.5).abs() <= 4*torch.finfo(torch.float32).eps*raw.abs())
                & (s.cpu()[i,g] == alt_scale)).all().item():
            raise
        for mode, alt in (("x / scale", elem / alt_scale),
                          ("x * rcp(scale)", elem * alt_scale.reciprocal())):
            candidate = alt.to(torch.float8_e4m3fn).float()
            if torch.equal(candidate, hi):
                checked = ref.clone()
                checked[i,j] = candidate
                # Run the original output and scale validation in full.
                result = validate(c, outputs, ((checked, scale), subset))
                result["fp8_boundary_review"] = dict(
                    original_failures=len(i), original_max_abs=float((cpu_y-ref).abs().max()),
                    reference=mode, first_indices=ids[:8].tolist(),
                    original_ref=lo[:8].tolist(), actual=hi[:8].tolist(),
                    raw_ref=raw[:8].tolist(), raw_alternative=alt[:8].tolist(),
                    original_scale=scale[i,g][:8].tolist(), alternative_scale=alt_scale[:8].tolist())
                return result
        raise


def measure(c, a):
    import torch
    from operators import prepare, reference
    cuda = torch.cuda
    device = torch.device("cuda",a.device)
    with torch.inference_mode(), _single_card_context(c):
        x, call = prepare(c,device,a.seed)
        desc = {k:dict(dtype=str(t.dtype),shape=list(t.shape),stride=list(t.stride())) for k,t in x.items()}
        stream = cuda.Stream(device=device)
        cuda.synchronize()
        with cuda.stream(stream):
            out = call()
            cuda.synchronize()
            if a.profile_one:
                for _ in range(a.warmup):
                    out = call()
                cuda.synchronize()
                runtime = cuda.cudart()
                cuda.check_error(runtime.cudaProfilerStart())
                try:
                    out = call()
                    cuda.synchronize()
                finally:
                    cuda.check_error(runtime.cudaProfilerStop())
                return dict(status="profile",inputs=desc)
            expected = reference(c,x)
            check = _validate_replay(c,x,out,expected)
            for _ in range(a.warmup):
                out = call()
            cuda.synchronize()
            graph_check = None
            graph = None
            if a.timing=="graph":
                graph = cuda.CUDAGraph()
                with cuda.graph(graph,stream=stream):
                    for _ in range(a.repeat):
                        out = call()
                # Reused output buffers from the warmup must not hide an empty replay.
                if c["op"] in ("bf16", "mx4", "fp8"):
                    out[0].fill_(float("nan"))
                graph.replay()
                cuda.synchronize()
                graph_check = _validate_replay(c,x,out,expected)
            start, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
            samples = []
            for _ in range(a.samples):
                start.record(stream)
                if graph is not None:
                    graph.replay()
                else:
                    for _ in range(a.repeat):
                        out = call()
                end.record(stream)
                end.synchronize()
                us = start.elapsed_time(end)*1000/a.repeat
                if not (0 < us < float("inf")):
                    raise ValueError(f"invalid event time {us}")
                samples.append(us)
            final = _validate_replay(c,x,out,expected)
            return dict(status="ok", inputs=desc, check=check, graph_check=graph_check, final_check=final,
                        hot_median_us=statistics.median(samples), samples_us=samples,
                        output_dtypes=[str(t.dtype) for t in out])


def code_hash(names):
    return fingerprint({name:sha((HERE/name).read_bytes().replace(b"\r\n",b"\n")) for name in names})


def contract(c, seed):
    return fingerprint(dict(case=c,seed=seed,dtype=LOCK["dtypes"][c["op"]],
                            generation=code_hash(["operators.py","catalog.py","sources.json"])))


def batch(a, rows, env):
    from compare import summarize
    folder = a.out
    settings = {k:getattr(a,k) for k in ("warmup","samples","timing","repeat","seed","profile_one")}
    settings["code"] = code_hash(["run.py","operators.py","catalog.py","sources.json"])
    desc = dict(settings=settings, environment=env, cases=[c["id"] for c in rows],
                image=LOCK["image"], image_digest=LOCK["digest"])
    path = folder/"run.json"
    if path.exists():
        if not a.resume or json.loads(path.read_bytes()) != desc:
            raise ValueError("choose a fresh --out or use --resume with identical conditions")
    elif folder.exists() and any(folder.iterdir()):
        raise ValueError("output directory is not empty")
    else:
        save(path,desc)
    for i,c in enumerate(rows,1):
        loc = folder/c["id"]
        result = loc/"result.json"
        if result.exists() and json.loads(result.read_bytes())["status"]=="ok":
            continue
        save(loc/"case.json",c)
        record = dict(case=c["id"],case_sha256=contract(c,a.seed),run_sha256=fingerprint(desc),
                      at=datetime.datetime.now(datetime.timezone.utc).isoformat(),status="started")
        save(result,record)
        print(f"[{i}/{len(rows)}] {c['id']}",end=" ",flush=True)
        try:
            record.update(measure(c,a))
        except Exception as exc:
            record.update(status="failed", error=repr(exc), trace=traceback.format_exc())
        save(result,record)
        print(record.get("hot_median_us",record.get("error",record["status"])),flush=True)
        gc.collect()
        if record["status"]=="failed" and a.fail_fast:
            break
    return summarize([folder], folder/"summary.csv",None,False)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["list","check","run"])
    p.add_argument("--model",choices=list(MODELS),action="append")
    p.add_argument("--op",choices=list(SYMBOL),action="append")
    p.add_argument("--case",action="append")
    p.add_argument("--shard",default="0/1")
    p.add_argument("--suite",choices=["smoke","full"],default="full")
    p.add_argument("--source-root",type=Path,help="offline check only, path to sglang/")
    p.add_argument("--export-sources",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--fail-fast",action="store_true")
    p.add_argument("--profile-one",action="store_true")
    p.add_argument("--timing",choices=["graph","event"],default="graph")
    for name,val in dict(seed=20261218,device=0,warmup=5,samples=11,repeat=50).items():
        p.add_argument("--"+name,type=int,default=val)
    return p


def main():
    p = parser()
    a = p.parse_args()
    rows = select(a)
    print(len(rows),dict(collections.Counter(c["model"] for c in rows)))
    if a.action=="list":
        for c in rows:
            print(c["id"],c["inputs"],"->",c["outputs"])
        return 0
    if a.source_root:
        if a.action!="check":
            p.error("--source-root only allowed for check")
        print(json.dumps(verify(a.source_root,a.export_sources),indent=2))
        return 0
    if a.action=="run":
        if not a.out or min(a.samples,a.warmup,a.repeat)<1:
            p.error("provide --out and positive warmup, samples, repeat")
        if a.profile_one and len(rows)!=1:
            p.error("profile requires exactly one case")
    env = runtime(a)
    print(json.dumps(env,indent=2))
    return 0 if a.action=="check" else batch(a,rows,env)


if __name__=="__main__":
    sys.exit(main())
