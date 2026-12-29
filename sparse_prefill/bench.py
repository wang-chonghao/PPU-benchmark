"""Compare PPU 1.5 Sparse Prefill variants to the pinned SGLang op."""
import argparse
import ctypes as ct
import importlib
import json
import math
from pathlib import Path
import statistics
import sys

import torch
from audit import inspect

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model_suite"))
import catalog
import operators
import run as suite

SEED = 20261218
CONTRACT = {
    128: "67f6c925ddac6df24254a2067bdd5ba5941de38305f0d2f8aceab1cc3ac854d7",
    1024: "bf2c7135745ffd717ab14bb8cff99096d46b2659e48cadc236246a84182a11c3",
}


def case_for(rows):
    key = f"v4__attention__sparse__q{rows}_kv8192_r0"
    case = next(c for c in catalog.cases() if c["id"] == key)
    if suite.contract(case, SEED) != CONTRACT[rows]:
        raise ValueError("model_suite case or input generator changed. Check the checkout.")
    return case


def validate_inputs(x, rows, device):
    spec = dict(q=((rows, 128, 512), torch.bfloat16), kv=((8192, 1, 512), torch.bfloat16),
                indices=((rows, 1, 128), torch.int32), lengths=((rows,), torch.int32),
                sink=((128,), torch.float32))
    for name, (shape, dtype) in spec.items():
        t = x[name]
        if (tuple(t.shape) != shape or not t.is_contiguous() or t.dtype != dtype
                or t.device != device or t.data_ptr() % 16):
            raise ValueError(f"unsupported layout, alignment, dtype or device for {name}")
    idx = x["indices"].cpu()
    if not (x["lengths"].cpu().eq(128).all() and idx.min() >= 0 and idx.max() < 8192):
        raise ValueError("onebank requires exactly 128 valid KV indices on every row")


def bind(lib, x, rows, scale, stream, tsm_kib, out):
    so = ct.CDLL(str(lib.resolve()))
    so.sparse_error.argtypes = [ct.c_int]
    so.sparse_error.restype = ct.c_char_p
    so.sparse_configure.argtypes = [ct.c_int, ct.POINTER(ct.c_int)]
    so.sparse_configure.restype = so.sparse_launch.restype = ct.c_int
    so.sparse_launch.argtypes = [ct.c_int, ct.c_int, ct.c_float] + [ct.c_void_p] * 8

    def check(code):
        if code:
            raise RuntimeError(f"HGGC {code}: {so.sparse_error(code)!r}")

    blocks = ct.c_int()
    tsm = tsm_kib * 1024
    check(so.sparse_configure(tsm, ct.byref(blocks)))
    if blocks.value < 1:
        raise RuntimeError("insufficient resources for one CTA")
    args = [tsm, rows, scale, *(x[k].data_ptr() for k in ("q", "kv", "indices", "sink")),
            *(t.data_ptr() for t in out), stream.cuda_stream]

    def launch():
        check(so.sparse_launch(*args))
        return out
    return launch, blocks.value


def reference(q, kv, idx, sink, scale):
    # Float32 CPU. KV supplies both K and V. Sink enters only the Y denominator.
    a = kv[idx.long()]
    scores = torch.bmm(q, a.transpose(1, 2)) * scale
    sink_col = sink.view(1, -1, 1).expand(len(q), -1, -1)
    probs = torch.cat((scores, sink_col), -1).softmax(-1)[..., :-1]
    return torch.bmm(probs, a), scores.amax(-1), scores.logsumexp(-1)


def accuracy(x, official, candidate, scale, name="onebank"):
    if any(t.shape != x["q"].shape or t.dtype != torch.bfloat16
           for t in [official[0], candidate[0]]):
        raise ValueError("invalid Y shape or dtype")
    kv = x["kv"][:, 0].cpu().float()
    sink = x["sink"].cpu().float()
    idx = x["indices"][:, 0].cpu()
    results = {}

    def compare(key, actual, expected, atol=.003, rtol=.025):
        if actual.shape != expected.shape:
            raise ValueError(f"{key} shape mismatch")
        item = results.setdefault(key, dict(max_abs=0., mismatches=0, elements=0,
                                            nonfinite=0, atol=atol, rtol=rtol))
        diff = (actual - expected).abs()
        finite = torch.isfinite(diff)
        item["nonfinite"] += int((~finite).sum())
        item["max_abs"] = max(item["max_abs"], float(diff.masked_fill(~finite, 0.).max()))
        item["elements"] += diff.numel()
        item["mismatches"] += int((~finite | (diff > atol + rtol * expected.abs())).sum())

    for start in range(0, len(idx), 8):
        s = slice(start, start + 8)
        ref, top, lse = reference(x["q"][s].cpu().float(), kv, idx[s], sink, scale)
        base = official[0][s].cpu().float()
        got = candidate[0][s].cpu().float()
        compare("official_vs_cpu", base, ref)
        compare(f"{name}_vs_cpu", got, ref)
        compare(f"{name}_vs_official", got, base)
        compare("max_vs_cpu", candidate[1][s].cpu(), top, 1e-4, 1e-4)
        compare("lse_vs_cpu", candidate[2][s].cpu(), lse, 1e-4, 1e-4)
    return results


def measure(fn, stream, expected, args):
    cuda = torch.cuda
    for _ in range(args.warmup):
        out = fn()
    cuda.synchronize()

    def verify():
        for t, want in zip(out, expected):
            if not torch.equal(t.cpu(), want):
                raise ValueError("replayed output changed from validated output")

    graph = None
    if args.timing == "graph":
        graph = cuda.CUDAGraph()
        with cuda.graph(graph, stream=stream):
            for _ in range(args.repeat):
                out = fn()
        for t in out:
            t.fill_(math.nan)
        graph.replay()
        cuda.synchronize()
        verify()
    start, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
    times = []
    for _ in range(args.samples):
        start.record(stream)
        if graph is not None:
            graph.replay()
        else:
            for _ in range(args.repeat):
                out = fn()
        end.record(stream)
        end.synchronize()
        us = start.elapsed_time(end) * 1000 / args.repeat
        if not 0 < us < math.inf:
            raise ValueError(f"invalid event time {us}")
        times.append(us)
    verify()
    return dict(hot_median_us=statistics.median(times), samples_us=times)


@torch.inference_mode()
def run(a, record):
    c = case_for(a.rows)
    record.update(case=c["id"], case_sha256=CONTRACT[a.rows], seed=SEED,
                  image_digest=c["image_digest"], sdk_audit=inspect(a.build))
    if any(item["mismatches"] for item in record["sdk_audit"].values()):
        raise ValueError("failed PASM audit")
    built = json.loads((a.build / "audit.json").read_text())
    if built != record["sdk_audit"]:
        raise ValueError("binary or build evidence changed since audit")
    device = torch.device("cuda", a.device)
    cuda = torch.cuda
    cuda.set_device(device)
    record.update(device=cuda.get_device_name(device), torch_version=str(torch.__version__),
                  cu_count=cuda.get_device_properties(device).multi_processor_count)
    module = importlib.import_module(c["entry"].split(":")[0])
    record["official_source_sha256"] = catalog.sha(Path(module.__file__).read_bytes())
    if record["official_source_sha256"] != c["source_sha256"]:
        raise ValueError("SGLang flash_mla.py does not match model_suite/sources.json")
    scale = c["params"]["scale"]
    x, official = operators.prepare(c, device, SEED)
    validate_inputs(x, a.rows, device)
    stream = cuda.Stream(device=device)
    cuda.synchronize()
    # Reuse the same output addresses for the control, including graph replay.
    rows = a.rows
    stat = dict(device=x["q"].device, dtype=torch.float32)
    out = (torch.empty_like(x["q"]), torch.empty((rows, 128), **stat),
           torch.empty((rows, 128), **stat))
    cuda.synchronize()
    with cuda.stream(stream):
        base = official()
        cuda.synchronize()
        record["onebank_grid"] = 2 * rows
        baseline = None
        for name, kernel, kib in (("onebank", "onebank", 88),
                                  ("onebank160", "onebank", 160),
                                  ("carry", "carry", 120)):
            print(f"Checking {name} ({kib} KiB)", flush=True)
            fn, residency = bind(a.build / f"{kernel}.so", x, rows, scale, stream, kib, out)
            record[name + "_max_ctas_per_cu"] = residency
            record[name] = dict(kernel=kernel, dynamic_tsm_kib=kib)
            for tensor in out:
                tensor.fill_(math.nan)
            got = fn()
            cuda.synchronize()
            checked = tuple(t.cpu() for t in got)
            if name == "onebank160":
                # Exact match to a CPU-validated kernel with identical PASM.
                record["control_equal"] = all(torch.equal(t, ref)
                                              for t, ref in zip(checked, baseline))
                if not record["control_equal"]:
                    raise ValueError("onebank output changed with unused TSM padding")
            else:
                key = "accuracy" if name == "onebank" else "carry_accuracy"
                record[key] = accuracy(x, base, got, scale, name)
                if any(item["mismatches"] for item in record[key].values()):
                    raise ValueError(f"{name} failed numerical validation. Timing skipped.")
                if name == "onebank":
                    baseline = checked
                    record["official"] = measure(official, stream, tuple(t.cpu() for t in base), a)
            record[name].update(measure(fn, stream, checked, a))
            record[name]["vs_official"] = record["official"]["hot_median_us"] / record[name]["hot_median_us"]
            if name == "onebank160":
                summarize(record)
        record["speedup_carry_vs_onebank"] = (record["onebank"]["hot_median_us"] /
                                              record["carry"]["hot_median_us"])
        record["status"] = "ok"


def summarize(record):
    # Keep the control result even if carry subsequently fails validation.
    record["speedup"] = record["onebank"]["vs_official"]
    record["control_valid"] = (record["control_equal"] and
                               record["onebank_max_ctas_per_cu"] == 2 and
                               record["onebank160_max_ctas_per_cu"] == 1)
    t88 = record["onebank"]["hot_median_us"]
    record["speedup_1_to_2"] = (record["onebank160"]["hot_median_us"] / t88
                                 if record["control_valid"] else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, choices=tuple(CONTRACT), required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--timing", choices=["graph", "event"], default="graph")
    for name, default in dict(warmup=5, samples=11, repeat=50).items():
        p.add_argument("--"+name, type=int, default=default)
    a = p.parse_args()
    if min(a.samples, a.warmup, a.repeat) < 1 or a.out.exists():
        p.error("use positive counts and a fresh output file")
    record = dict(status="failed", timing=a.timing, samples=a.samples, warmup=a.warmup,
                  repeat=a.repeat, rows=a.rows)
    try:
        run(a, record)
    except Exception as exc:
        record["error"] = repr(exc)
        raise
    finally:
        suite.save(a.out, record)
        print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
