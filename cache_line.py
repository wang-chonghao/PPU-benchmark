"""PPU 1.5 effective allocation and linked replacement probes. See docs/CACHE_LINE.md."""
import argparse
from collections import defaultdict
import itertools
import json
import math
from pathlib import Path
import random
import re
import statistics as stat
import subprocess
import sys

from cache_probe import DOWNSTREAM, POLICIES, counters, run, save, sha, write_csv

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "cache_line.cu"
FILES = [SRC, ROOT / "cache_line_walk.h", ROOT / "gemm_calibration/native_common.cuh",
         ROOT / "cache_probe.py", Path(__file__).resolve()]
LEVELS = {"kvd": ("ca", 64), "l15": ("cr", 1536), "llc": ("bl", 32768)}
# Same distance, different aligned boundaries. Also probe the aligned distances.
PAIRS = [(0, 64), (64, 64), (192, 64), (448, 64), (0, 128), (0, 256), (0, 512)]
STRIDES = [64, 128, 256, 512, 1024]
# Fractions of the nominal number of 64-byte sectors.
FRACTIONS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 28, 32, 36, 40]
FIELDS = ["policy", "pattern", "count", "step", "start", "seed", "rounds",
          "pressure", "refresh", "target"]


def plan(suite, level, seed, kib=None, pressure_pct=None, point_pct=None, stride=None,
         offset=0):
    policy, default = LEVELS[level]
    kib = default if kib is None else kib
    if not 32 <= kib <= 65536 or kib % 4:
        raise ValueError("capacity must be 32..65536 KiB, divisible by 4")
    n = kib * 16
    cases = []

    def add(pattern, count, step, start=0, rounds=2, pressure=0, refresh=0, target=0):
        case = dict(level=level, kib=kib, policy=policy, pattern=pattern, count=count,
                    step=step, start=start, seed=seed, rounds=rounds, pressure=pressure,
                    refresh=refresh, target=target)
        case["id"] = level + "-" + "-".join(str(case[k]) for k in FIELDS[1:])
        cases.append(case)

    smoke = suite == "smoke"
    if smoke or suite == "capacity":
        sizes = ([n//32, n*5//4] if smoke else [n*x//32 for x in FRACTIONS])
        if point_pct:
            sizes = sorted({max(8, round(n*x/100)) for x in point_pct})
        for step in ([stride] if stride else ([64, 256] if smoke else STRIDES)):
            for count in sizes:
                add("regular", count, step, offset)
                if step > 64:
                    add("jitter", count, step, offset)
    if smoke or suite == "evict":
        # Refresh either the test arm (1) or the disjoint control arm (0).
        # Two independent launches probe A or B. Neither probe can warm the other.
        for pct in pressure_pct or ([100] if smoke else [0, 75, 100, 125, 150, 250]):
            pressure = round(kib*pct/100)*16
            for start, step in (PAIRS[:1] if smoke else PAIRS):
                for refresh, target in itertools.product(range(2), repeat=2):
                    add("evict", kib//4, step, start, 1, pressure, refresh, target)
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("duplicate scan points after rounding")
    return cases


def audit(isa, resources):
    sections = re.split(r"Disassembly of section \.text\.kernel\.", isa)[1:]
    kernels = {s.split(":", 1)[0]: s for s in sections}
    report = {}
    for policy, _ in LEVELS.values():
        name = "line_" + policy
        body = kernels.get(name, "")
        info = re.search(r"Func \d+ " + name + r" RESOURCE INFO:(.*?)(?=Func \d+ .*? RESOURCE INFO:|\Z)",
                         resources, re.S)
        if not info or not re.search(r"STACK SIZE:\s*0\b", info[1]):
            raise ValueError(name + ": stack usage not verified")
        phases = body.split("smem.get.time")
        expected = "vmem.ld.b32" + POLICIES[policy]
        if (len(phases) != 3 or re.findall(r"\b(?:s|v)mem\.ld[\w.]+", body) != [expected]*2
                or re.search(r"private|vlocal", body)):
            raise ValueError(name + ": unexpected loads, clock reads or spills")
        for phase in phases[:2]:
            before, after = phase.split(expected)
            # SDK 2.2.2 indexed load writes the very register used for the next address.
            addr = re.match(r"\s*(vreg\d+),\s*\[0x0 \+ \1 \* 0x4\]", after)
            if not (addr and "vldcnt(0)" in before and
                    re.search(r"s\.cbr\..*?<BB.*?vldcnt\(0\).*?v\.cmp[^\n]*\b"+addr[1]+r"\b",
                              after, re.S)):
                raise ValueError(name + ": load chain or completion before timestamp not verified")
        report[name] = dict(load=expected, clocks=2, stack=0)
    return report


def hashes(exe):
    return {p.name: sha(p) for p in FILES + [exe]}


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    exe = out/"probe"
    sdk = run(["hgcc", "--version"], out/"version.txt")
    run(["hgcc", "-O3", "-std=c++17", "-arch=ppu_15", "-x", "hg", SRC, "-o", exe],
        out/"build.log")
    pasm = run(["hgobjdump", "--dump-isa", exe], out/"probe.pasm")
    resource = run(["hgobjdump", "--dump-resource-usage=all", exe], out/"resources.txt")
    checks = audit(pasm, resource)
    save(out/"build.json", dict(sdk=sdk, hashes=hashes(exe), audit=checks))
    print("PASM OK:", ", ".join(checks))


def cmd(exe, c, samples, profile):
    return [exe, *(c[key] for key in FIELDS), samples, int(profile)]


def parse_samples(c, log, samples):
    plan_line = re.search(r"^PLAN (\d+) (\d+) (\d+) (\d+) (\d+)", log, re.M)
    n = c["count"]
    prefix = 5*n+c["pressure"] if c["pattern"] == "evict" else n
    probe = n*c["rounds"]
    if not plan_line or (int(plan_line[2]), int(plan_line[3])) != (prefix, probe):
        raise ValueError("device walk differs from plan")
    rows = re.findall(r"^SAMPLE (\d+) (\S+) (\d+)", log, re.M)
    if [int(i) for i, _, _ in rows] != list(range(samples)):
        raise ValueError("missing samples")
    us = [float(t) for _, t, _ in rows]
    ticks = [int(v) for _, _, v in rows]
    if not all(0 < v < math.inf for v in us+ticks):
        raise ValueError("invalid timer")
    return dict(prefix_loads=prefix, probe_loads=probe, event_us=us, ticks=ticks)


def profile(exe, c, out):
    out.mkdir()
    log = run(["acu", "--clock-control", "none", "--cache-control", "all",
               "--profile-from-start", "off", "--set=full", "--target-processes", "all",
               "-o", out/"report", *cmd(exe, c, 1, True)], out/"acu.log")
    if "PROFILE_OK" not in log:
        raise ValueError("missing ACU checksum")
    run(["acu", "-i", out/"report.acurep", "--page", "raw", "--csv",
         "--csv-file", out/"raw.csv"], out/"export.log")
    vals = counters(out/"raw.csv", "line_"+c["policy"])
    if DOWNSTREAM[c["policy"]] not in vals:
        raise ValueError("missing downstream counter; inspect "+str(out/"raw.csv"))
    return vals


def collect(args, cases):
    out, b = args.out.resolve(), args.build.resolve()
    exe = b/"probe"
    info = json.loads((b/"build.json").read_text())
    if info["hashes"] != hashes(exe):
        raise ValueError("source or binary changed, rebuild")
    config = dict(build=info, cases=cases, samples=args.samples, acu=args.acu)
    out.mkdir(parents=True, exist_ok=args.resume)
    if args.resume:
        if json.loads((out/"plan.json").read_text()) != config:
            raise ValueError("resume requires identical settings")
    else:
        save(out/"plan.json", config)
    run(["ppu-smi", "-q"], out/"inventory.txt")
    if args.acu:
        run(["acu", "--version"], out/"acu-version.txt")
    order = cases.copy()
    random.Random(args.seed).shuffle(order)
    failures = []
    for i, c in enumerate(order):
        d = out/c["id"]
        if (d/"ok.json").exists():
            continue
        d.mkdir(exist_ok=True)
        trial = d/("run-"+str(len(list(d.glob("run-*")))))
        trial.mkdir()
        print(f"{i+1}/{len(cases)}", c["id"], flush=True)
        try:
            log = run(cmd(exe, c, args.samples, False), trial/"event.log")
            raw = parse_samples(c, log, args.samples)
            if args.acu:
                # Prefix reference repeats exactly the same priming and pressure accesses.
                raw["ref"] = profile(exe, dict(c, rounds=0), trial/"prefix")
                raw["all"] = profile(exe, c, trial/"whole")
            save(d/"ok.json", dict(run=trial.name, **raw))
        except (ValueError, RuntimeError, subprocess.TimeoutExpired) as e:
            print("FAILED", c["id"], e, file=sys.stderr)
            failures.append(c["id"])
            if len(failures) >= 3:
                break
    summarize(out)
    if failures:
        raise SystemExit("inspect failures then --resume: "+str(failures))


def record(c, raw):
    n = raw["probe_loads"]
    times = [v/n for v in raw["ticks"]]
    t = stat.median(times)
    row = dict(c, prefix_loads=raw["prefix_loads"], probe_loads=n,
               event_us=stat.median(raw["event_us"]), ticks_per_load=t,
               mad=stat.median(abs(v-t) for v in times))
    if "all" in raw:
        metric = DOWNSTREAM[c["policy"]]
        unit = 1 if metric == "l2_tx" else 64
        for part in ("ref", "all"):
            vals = raw[part]
            row.update({part+"_"+key: value for key, value in vals.items()})
            if vals.get("duration_ns") and "cu_cycles" in vals:
                row[part+"_MHz"] = 1000*vals["cu_cycles"]/vals["duration_ns"]
        ratio = (raw["all"][metric]-raw["ref"][metric])/(unit*n)
        row["downstream_per_load"] = ratio
        row["counter_check"] = "out_of_range" if not -0.05 <= ratio <= 1.05 else "check_repeats"
        if "ref_MHz" in row and "all_MHz" in row and abs(row["ref_MHz"]-row["all_MHz"])>50:
            row["counter_check"] = "frequency_change"
    return row


def capacity(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["pattern"], r["step"]].append(r)
    out = []
    for (pattern, step), series in sorted(groups.items()):
        series.sort(key=lambda r: r["count"])
        for col in ("ticks_per_load", "downstream_per_load"):
            if not all(col in r for r in series):
                continue
            vals = [r[col] for r in series]
            item = dict(pattern=pattern, stride_B=step, start_B=series[0]["start"], metric=col,
                        first=vals[0], last=vals[-1], status="insufficient")
            out.append(item)
            if len(vals) < 4:
                continue
            if col == "ticks_per_load":
                lo, hi = stat.median(vals[:2]), stat.median(vals[-2:])
                if hi-lo <= max(lo*0.1, 4*stat.median(r["mad"] for r in series)):
                    continue
                cut = (lo+hi)/2
            else:
                if any(v.get("counter_check")=="frequency_change" for v in series):
                    continue
                if min(vals)<-0.05 or max(vals)>1.05 or vals[0]>.25 or vals[-1]<.75:
                    continue
                cut = .5
            crossed = [i for i,v in enumerate(vals) if v>=cut]
            if not crossed or crossed[0]==0 or crossed != list(range(crossed[0],len(vals))):
                item["status"] = "ambiguous"
                continue
            i = crossed[0]
            item.update(status="bracket_only", threshold=cut, below_points=series[i-1]["count"],
                        above_points=series[i]["count"])
    return out


def eviction(rows):
    groups = defaultdict(dict)
    for r in rows:
        groups[r["pressure"], r["start"], r["step"]][r["refresh"], r["target"]] = r
    out = []
    for (pressure, start, step), g in sorted(groups.items()):
        row = dict(pressure_KiB=pressure/16, anchor_offset_B=start, peer_offset_B=start+step, distance_B=step,
                   expected_same_if_line_B="|".join(str(z) for z in STRIDES
                                                    if start//z == (start+step)//z))
        out.append(row)
        if len(g)!=4:
            row["status"]="missing_arm"
            continue
        for target, name in enumerate("AB"):
            control, refreshed = g[0,target], g[1,target]
            row[name+"_control"] = control["ticks_per_load"]
            row[name+"_refresh"] = refreshed["ticks_per_load"]
            row[name+"_delta"] = row[name+"_control"]-row[name+"_refresh"]
            row[name+"_noise"] = max(3*(control["mad"]+refreshed["mad"]), .05*row[name+"_control"])
            if "downstream_per_load" in control and "downstream_per_load" in refreshed:
                row[name+"_downstream_delta"] = control["downstream_per_load"]-refreshed["downstream_per_load"]
        if any(v.get("counter_check") in ("out_of_range", "frequency_change") for v in g.values()):
            row["counter_warning"]="verify_raw_reports"
        if not pressure:
            row["status"]="zero_pressure_control"
        elif row["A_delta"] <= row["A_noise"]:
            row["status"]="no_anchor_contrast"
        else:
            row["B_over_A"]=row["B_delta"]/row["A_delta"]
            row["status"]="peer_signal" if row["B_delta"]>row["B_noise"] else "peer_unresolved"
    return out


def summarize(out):
    config=json.loads((out/"plan.json").read_text())
    rows, missing=[], []
    for c in config["cases"]:
        ok=out/c["id"]/"ok.json"
        if not ok.exists():
            missing.append(c["id"])
        else:
            rows.append(record(c, json.loads(ok.read_text())))
    write_csv(out/"points.csv", rows)
    write_csv(out/"capacity.csv", capacity([r for r in rows if r["pattern"]!="evict"]))
    write_csv(out/"eviction.csv", eviction([r for r in rows if r["pattern"]=="evict"]))
    save(out/"coverage.json", dict(complete=len(rows), expected=len(config["cases"]),
                                   missing=missing, acu=config["acu"]))
    print(f"{len(rows)}/{len(config['cases'])} points in {out}")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="action", required=True)
    for action in ["build","plan","run","summarize"]:
        p=sub.add_parser(action)
        if action!="plan":
            p.add_argument("out",type=Path)
        if action=="run":
            p.add_argument("--build",type=Path,required=True)
            p.add_argument("--samples",type=int,default=5)
            p.add_argument("--acu",action="store_true")
            p.add_argument("--resume",action="store_true")
        if action in ("plan","run"):
            p.add_argument("--level",choices=LEVELS,required=True)
            p.add_argument("--suite",choices=["smoke","capacity","evict"],default="smoke")
            p.add_argument("--kib",type=int,help="nominal cache size for the scan")
            p.add_argument("--seed",type=int,default=17)
            p.add_argument("--pressure-pct",type=int,nargs="+",help="evict: total pressure as %% of cache")
            p.add_argument("--point-pct",type=float,nargs="+",help="capacity: %% of cache / 64 B")
            p.add_argument("--stride",type=int,choices=STRIDES)
            p.add_argument("--offset",type=int,choices=range(0,1024,64),default=0)
    args=ap.parse_args()
    if args.action=="build":
        return build(args.out.resolve())
    if args.action=="summarize":
        return summarize(args.out.resolve())
    if not 0<=args.seed<2**32 or not 1<=getattr(args,"samples",1)<=101:
        ap.error("bad seed or samples")
    if args.pressure_pct and (args.suite!="evict" or any(x<0 or x>400 for x in args.pressure_pct)):
        ap.error("--pressure-pct requires evict and values in [0,400]")
    if (args.point_pct or args.stride or args.offset) and args.suite!="capacity":
        ap.error("--point-pct, --stride and --offset require capacity")
    if args.point_pct and any(not 0<x<=150 for x in args.point_pct):
        ap.error("point percentages must be in (0,150]")
    cases=plan(args.suite,args.level,args.seed,args.kib,args.pressure_pct,args.point_pct,args.stride,args.offset)
    if args.action=="plan":
        print(json.dumps(cases,indent=2))
    else:
        collect(args,cases)


if __name__=="__main__":
    main()
