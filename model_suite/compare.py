"""Join only matching, validated operator contracts. No external dependencies."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import statistics
import sys

from catalog import LOCK, MODELS, cases, fingerprint
from run import contract


def positive(value):
    v = float(value)
    if not 0 < v < math.inf:
        raise ValueError(f"invalid time {value}")
    return v


def read_runs(folders, require_all):
    catalog = {c["id"]:c for c in cases()}
    seen = set()
    batch_key = None
    for folder in folders:
        run = json.loads((folder/"run.json").read_bytes())
        settings, env = run["settings"],run["environment"]
        d = env["device"]
        key = (settings,env["versions"],d["name"],d["cus"],d["capability"],env["torch"],
               {k:v for k,v in env["env"].items() if not k.endswith("VISIBLE_DEVICES")})
        if batch_key is not None and key!=batch_key:
            raise ValueError("incompatible devices, settings, versions or code across shards")
        batch_key = key
        if run["image_digest"]!=LOCK["digest"]:
            raise ValueError("wrong source lock")
        for name in run["cases"]:
            if name in seen:
                raise ValueError(f"duplicate measurement: {name}")
            seen.add(name)
            c = catalog[name]
            token = contract(c, settings["seed"])
            loc = folder/name
            path = loc/"result.json"
            r = dict(status="missing")
            if path.is_file():
                r = json.loads(path.read_bytes())
                if (r["case"]!=name or r["case_sha256"]!=token or
                        r["run_sha256"]!=fingerprint(run) or json.loads((loc/"case.json").read_bytes())!=c):
                    raise ValueError(f"case/run mismatch: {name}")
            us, noise = "", ""
            if r["status"]=="ok":
                samples = list(map(positive,r["samples_us"]))
                if (not r.get("check") or not r.get("final_check") or len(samples)!=settings["samples"]
                        or statistics.median(samples)!=positive(r["hot_median_us"])):
                    raise ValueError(f"invalid measurement: {name}")
                us = r["hot_median_us"]
                noise = round(100*statistics.median(abs(x-us) for x in samples)/us,3)
            yield dict(case=name,case_sha256=token,model=c["model"],checkpoint=MODELS[c["model"]]["repo"],
                       role=c["role"],scenario=c["scenario"],op=c["op"],entry=c["entry"],
                       dtype=LOCK["dtypes"][c["op"]],inputs=json.dumps(c["inputs"]),outputs=json.dumps(c["outputs"]),
                       device=d["name"],ordinal=d["ordinal"],timing="profile" if settings["profile_one"] else settings["timing"],
                       status=r["status"],hot_median_us=us,mad_pct=noise,gtsim_tile_us="",error_pct="",
                       abs_error_pct="",accuracy_pct="",error=r.get("error",""))
    if require_all and seen!=set(catalog):
        raise ValueError(f"{len(set(catalog)-seen)} cases absent from run manifests")


def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(folders, out, sim, require_all):
    rows = sorted(read_runs(folders,require_all),key=lambda r:r["case"])
    by_name = {r["case"]:r for r in rows}
    seen = set()
    groups = defaultdict(list)
    if sim:
        with sim.open(newline="",encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not {"case","case_sha256","gtsim_tile_us"} <= set(reader.fieldnames or []):
                raise ValueError("need case,case_sha256,gtsim_tile_us")
            for v in reader:
                name = v["case"]
                r = by_name.get(name)
                if not r or name in seen or r["case_sha256"]!=v["case_sha256"]:
                    raise ValueError(f"unknown, duplicate or stale prediction: {name}")
                seen.add(name)
                if not v["gtsim_tile_us"].strip():
                    continue
                if r["status"]!="ok":
                    raise ValueError(f"not comparable: {name}")
                pred = positive(v["gtsim_tile_us"])
                err = 100*(pred/r["hot_median_us"]-1)
                r.update(gtsim_tile_us=pred,error_pct=round(err,4),abs_error_pct=round(abs(err),4),
                         accuracy_pct=round(100-abs(err),4))
                for k in ("all","model/"+r["model"],"op/"+r["op"]):
                    groups[k].append(err)
        if not groups:
            raise ValueError("no comparable predictions")
    write(out,rows)
    print("status",dict(Counter(r["status"] for r in rows)),out)
    if groups:
        stats = [dict(group=k,n=len(v),mape_pct=statistics.mean(map(abs,v)),
                      median_ape_pct=statistics.median(map(abs,v)),bias_pct=statistics.mean(v))
                 for k,v in sorted(groups.items())]
        write(out.with_name(out.stem+"-stats.csv"),stats)
        print(stats[0])
    return int(any(r["status"] not in ("ok","profile") for r in rows))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders",type=Path,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--sim",type=Path)
    p.add_argument("--require-all",action="store_true")
    a = p.parse_args()
    sys.exit(summarize(a.folders,a.out,a.sim,a.require_all))
