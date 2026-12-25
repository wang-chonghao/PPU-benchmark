"""PPU 1.5 effective read-fill, prefetch and warp address microbenchmarks."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "cache_probe.cu"
HEADER = ROOT / "gemm_calibration/native_common.cuh"
POLICIES = {"ca": "", "cr": ".kp1", "bl": ".kp6", "ba": ".kp7",
            "p128": ".pref128.kp6", "p256": ".pref256.kp6"}
SUITES = ("smoke", "fill", "prefetch", "alignment", "warp", "all")
# First level below each candidate. Never interpret a missing counter as zero.
DOWNSTREAM = {"ca": "l2_tx", "cr": "llc_B", "bl": "dram_B",
              "p128": "dram_B", "p256": "dram_B"}
METRICS = {
    "kvd_hit_pct": "kvd__requests_load_hit_rate.pct",
    "kvd_requests": "kvd__requests_pipe_lsu_mem_global_op_ld.sum",
    "l2_tx": "l2__transactions_pipe_l1_mem_global_op_ld.sum",
    "l2_B": "l2__bytes_load_pipe_l1.sum",
    "l2_hit_pct": "l2__requests_hit_rate.pct",
    "llc_B": "llc__bytes_load_pipe_fabric.sum",
    "llc_hit_pct": "llc__requests_hit_rate.pct",
    "dram_B": "dram__bytes_read.sum",
    "cu_cycles": "cu__cycles_elapsed.avg",
    "duration_ns": "ppu__time_duration.sum",
}


def plan(suite):
    cases = {}

    def add(policy, delta=None, lanes=1, start=0, stride=1, unique=None):
        unique = lanes if unique is None else unique
        kernel = "cp_" + policy + ("_one" if delta is None else "_pair")
        key = f"{kernel}-w{lanes}-a{start}-d{delta or 0}-s{stride}-u{unique}"
        cases[key] = dict(id=key, kernel=kernel, policy=policy, start_B=start,
                          delta_B=delta or 0, lanes=lanes, stride_words=stride, unique=unique)

    if suite == "smoke":
        for policy in POLICIES:
            add(policy)
            add(policy, 64)
        add("bl", 0)
        add("bl", 512)
        add("ca", lanes=32, start=4)
        add("ca", lanes=32, stride=16)
    if suite in ("fill", "all"):
        for policy in ("ca", "cr", "bl", "ba"):
            add(policy)
            for delta in (0, 4, 12, 16, 28, 32, 48, 60, 64, 96, 124, 128, 192, 252, 256, 512):
                add(policy, delta)
            for boundary in (16, 32, 64, 128, 256):
                for start in (boundary-8, boundary-4):
                    add(policy, 4, start=start)
    if suite in ("prefetch", "all"):
        for policy in ("bl", "p128", "p256"):
            for lanes in (1, 16, 32):
                add(policy, lanes=lanes)
                for delta in (0, 64, 128, 192, 256, 512):
                    if delta == 0 or delta >= lanes * 4:
                        add(policy, delta, lanes)
    if suite in ("alignment", "all"):
        for policy in ("ca", "cr", "bl", "ba"):
            for start in (0, 4, 16, 28, 32, 60, 64, 96, 124, 128):
                add(policy, lanes=32, start=start)
    if suite in ("warp", "all"):
        for policy in ("ca", "cr", "bl", "ba"):
            for stride in (1, 2, 4, 8, 16, 99):
                add(policy, lanes=32, stride=stride)
            for unique in (1, 2, 4, 8, 16, 32):
                add(policy, lanes=32, unique=unique)
    return list(cases.values())


def geometry(case):
    # Distinct blocks intersected by ONE instruction, not predicted hardware traffic.
    stride = case["stride_words"]
    addresses = {case["start_B"] + 4 * ((i * 13) % 32 if stride == 99 else
                                       (i % case["unique"]) * stride) for i in range(case["lanes"])}
    return {"unique_B": 4 * len(addresses),
            **{f"blocks_{b}B": len({a // b for a in addresses}) for b in (32, 64, 128, 256)}}


def audit(text):
    sections = re.split(r"Disassembly of section \.text\.kernel\.", text)[1:]
    kernels = {s.split(":", 1)[0]: s for s in sections}
    results = {}
    for tag, suffix in POLICIES.items():
        for kind in ("one", "pair"):
            name = f"cp_{tag}_{kind}"
            body = kernels.get(name, "")
            wanted = ["vmem.ld.b32" + suffix]
            if kind == "pair":
                wanted.append("vmem.ld.b32" + (".kp6" if tag.startswith("p") else suffix))
            actual = re.findall(r"\bvmem\.ld[\w.]+", body)
            if actual != wanted or re.search(r"\b(?:vlocal|private|vmem\.(?:ld|st)\.private)\.", body):
                raise ValueError(f"{name}: expected {wanted}, observed {actual}; check PASM")
            chunks = re.split(r"\bvmem\.ld[\w.]+", body)[1:]
            if not all("vldcnt(0)" in c for c in chunks) or "s.cbr" not in chunks[-1]:
                raise ValueError(name + ": unexpected wait or loop, check PASM")
            if kind == "pair":
                # SDK 2.2.2: x & 511 forms offset register of load 2.
                dest = re.match(r"\s*(vreg\d+),", chunks[0])
                mask = re.search(r"v\.and\.b32\s+(vreg\d+),\s*(vreg\d+),\s*0x1ff\b", chunks[0])
                address = chunks[1].splitlines()[0].split("[", 1)[-1]
                if not (dest and mask and dest[1] == mask[2] and
                        re.search(r"\b" + mask[1] + r"\b", address)):
                    raise ValueError(name + ": unverified load-to-address dependency")
            results[name] = actual
    return results


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run(cmd, log):
    with log.open("w", encoding="utf-8") as f:
        proc = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT, timeout=1200)
    if proc.returncode:
        raise RuntimeError(f"exit {proc.returncode}, see {log}")
    return log.read_text(encoding="utf-8", errors="replace")


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    exe = out / "probe"
    version = run(["hgcc", "--version"], out / "version.txt")
    run(["hgcc", "-O3", "-std=c++17", "-arch=ppu_15", "-x", "hg", SRC, "-o", exe],
        out / "build.log")
    pasm = run(["hgobjdump", "--dump-isa", exe], out / "probe.pasm")
    run(["hgobjdump", "--dump-resource-usage=all", exe], out / "resources.txt")
    checks = audit(pasm)
    save(out / "build.json", dict(sdk=version, binary=sha(exe), source=sha(SRC),
                                  header=sha(HEADER), driver=sha(Path(__file__)), kernels=checks))
    print("PASM OK:", len(checks), "kernels")


def counters(path, kernel):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if re.search(r"\b" + re.escape(kernel) + r"\b", r.get("Kernel Name") or "")]
    if len(rows) != 1:
        raise ValueError(f"expected one {kernel} launch in {path}, got {len(rows)}")
    raw = rows[0]
    values = {}
    for field, key in METRICS.items():
        try:
            v = float(raw[key].replace(",", ""))
        except (KeyError, ValueError, AttributeError):
            continue
        if math.isfinite(v) and v >= 0:
            values[field] = v
    return values


def collect(args):
    out, b = args.out.resolve(), args.build.resolve()
    exe = b / "probe"
    info = json.loads((b / "build.json").read_text())
    if (info["binary"], info["source"], info["header"], info["driver"]) != (
            sha(exe), sha(SRC), sha(HEADER), sha(Path(__file__))):
        raise ValueError("source/runner/binary mismatch, build again")
    cases = plan(args.suite)
    random.Random(args.seed).shuffle(cases)
    out.mkdir(parents=True, exist_ok=args.resume)
    config = dict(build=info, suite=args.suite, groups=args.groups, seed=args.seed,
                  samples=args.samples, acu=args.acu, cases=cases)
    if args.resume:
        if json.loads((out / "plan.json").read_text()) != config:
            raise ValueError("resume requires identical plan and build")
    else:
        save(out / "plan.json", config)
        run(["ppu-smi", "-q"], out / "inventory.txt")
        if args.acu:
            run(["acu", "--version"], out / "acu-version.txt")
    errors = []
    for i, c in enumerate(cases):
        folder = out / c["id"]
        if (folder / "ok.json").exists():
            continue
        folder.mkdir(exist_ok=True)
        attempt = len(list(folder.glob("run-*")))
        d = folder / f"run-{attempt}"
        d.mkdir()
        cmd = [exe, c["kernel"], args.groups, c["start_B"], c["delta_B"], c["lanes"],
               c["stride_words"], c["unique"], args.seed, args.samples]
        print(f"{i+1}/{len(cases)} {c['id']}", flush=True)
        try:
            log = run([*cmd, 0], d / "event.log")
            times = [float(t) for t in re.findall(r"^SAMPLE \d+ (\S+)", log, re.M)]
            if len(times) != args.samples or not all(0 < t < math.inf for t in times):
                raise ValueError("bad event samples")
            if args.acu:
                prefix = d / "report"
                log = run(["acu", "--clock-control", "none", "--cache-control", "all",
                           "--profile-from-start", "off", "--set=full", "--target-processes",
                           "all", "-o", prefix, *cmd, 1], d / "acu.log")
                if "PROFILE_OK" not in log:
                    raise ValueError("profiled checksum unconfirmed")
                run(["acu", "-i", d / "report.acurep", "--page", "raw", "--csv",
                     "--csv-file", d / "raw.csv"], d / "export.log")
                counters(d / "raw.csv", c["kernel"])
            save(folder / "ok.json", dict(run=d.name, event_us=times))
        except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            errors.append(c["id"])
            print("FAILED", exc, file=sys.stderr)
            if len(errors) >= 3:
                break
    summarize(out)
    if errors:
        raise SystemExit("failed cases, inspect logs and use --resume: " + str(errors))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def interpret(rows):
    # Compare like-for-like pairs, not two launches or different lane counts.
    lookup = {(r["policy"], r["lanes"], r["start_B"], r["delta_B"]): r
              for r in rows if r["kernel"].endswith("_pair")}
    for (p, lanes, start, delta), r in lookup.items():
        metric = DOWNSTREAM.get(p)
        if not metric:
            r["response"] = "bypass_control"
            continue
        key = metric + "_per_group"
        hit = lookup.get((p, lanes, 0, 0), {}).get(key)
        miss = lookup.get((p, lanes, 0, 512), {}).get(key)
        v = r.get(key)
        if None in (hit, miss, v) or hit <= 0 or miss < hit * 1.4:
            r["response"] = "inconclusive"
            continue
        fraction = (v - hit) / (miss - hit)
        r["extra_fraction"] = fraction
        r["response"] = ("near_same" if -0.2 <= fraction <= 0.2 else
                         "near_far" if 0.8 <= fraction <= 1.2 else "mixed")

    evidence = []
    for p, layer in (("ca", "KVD"), ("cr", "CE_L2"), ("bl", "LLC")):
        def status(a, d):
            return lookup.get((p, 1, a, d), {}).get("response", "missing")
        points = sorted(d for pol, w, a, d in lookup if pol == p and w == 1 and not a)
        candidates = []
        for size in (16, 32, 64, 128, 256):
            if not {0, size-4, size, 512}.issubset(points):
                continue
            aligned = all(status(0, d) == ("near_same" if d < size else "near_far")
                          for d in points)
            if aligned and status(size-8, 4) == "near_same" and status(size-4, 4) == "near_far":
                candidates.append(size)
        evidence.append(dict(level=layer, policy=p, counter=DOWNSTREAM[p],
                             candidate_fill_B=candidates[0] if len(candidates) == 1 else "",
                             status="candidate_only" if len(candidates) == 1 else "inconclusive"))
    return evidence


def summarize(out):
    cfg = json.loads((out / "plan.json").read_text())
    n = cfg["groups"]
    rows, missing = [], []
    for c in sorted(cfg["cases"], key=lambda c: c["id"]):
        folder = out / c["id"]
        if not (folder / "ok.json").exists():
            missing.append(c["id"])
            continue
        rec = json.loads((folder / "ok.json").read_text())
        times = rec["event_us"]
        med = statistics.median(times)
        r = dict(c, **geometry(c), groups=n, seed=cfg["seed"], median_us=med,
                 mad_pct=100*statistics.median(abs(t-med) for t in times)/med,
                 ns_per_group=1000*med/n)
        if cfg["acu"]:
            raw = counters(folder / rec["run"] / "raw.csv", c["kernel"])
            r.update(raw)
            r["absent"] = "|".join(k for k in METRICS if k not in raw)
            for key in ("kvd_requests", "l2_tx", "l2_B", "llc_B", "dram_B", "cu_cycles"):
                if key in raw:
                    r[key + "_per_group"] = raw[key]/n
            if raw.get("duration_ns") and raw.get("cu_cycles"):
                r["observed_MHz"] = raw["cu_cycles"]*1000/raw["duration_ns"]
        rows.append(r)
    evidence = interpret(rows)
    write_csv(out / "summary.csv", rows)
    write_csv(out / "fill_candidates.csv", evidence)
    save(out / "coverage.json", dict(completed=len(rows), missing=missing, total=len(cfg["cases"])))
    print(f"{len(rows)}/{len(cfg['cases'])} complete in {out}")
    for e in evidence:
        print(e["level"], e["status"], e["candidate_fill_B"])
    if missing:
        print("Incomplete suite. See coverage.json; do not use for calibration.", file=sys.stderr)
    return not missing


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("plan").add_argument("suite", choices=SUITES)
    for action in ("build", "run", "summarize"):
        p = sub.add_parser(action)
        p.add_argument("out", type=Path)
        if action == "run":
            p.add_argument("--build", type=Path, required=True)
            p.add_argument("--suite", choices=SUITES, default="smoke")
            p.add_argument("--samples", type=int, default=7)
            p.add_argument("--groups", type=int, default=4096)
            p.add_argument("--seed", type=int, default=173)
            p.add_argument("--acu", action="store_true")
            p.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(args.suite), indent=2))
    elif args.command == "build":
        build(args.out.resolve())
    elif args.command == "summarize":
        if not summarize(args.out):
            raise SystemExit(1)
    else:
        if (not 1 <= args.samples <= 101 or not 0 <= args.seed < 2**32 or
                not 256 <= args.groups <= 65536 or args.groups & (args.groups-1)):
            cli.error("samples 1..101, uint32 seed, groups power of two 256..65536")
        collect(args)


if __name__ == "__main__":
    main()
