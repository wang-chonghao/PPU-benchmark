import csv
import json
from types import SimpleNamespace
from unittest.mock import patch
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import cache_line as bench


class CacheLineTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"), "host g++ unavailable")
    def test_device_address_generator_on_host(self):
        with tempfile.TemporaryDirectory() as d:
            test = Path(d)/"walk"
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                            bench.ROOT/"test_cache_line.cpp", "-o", test], check=True)
            subprocess.run([test], check=True)

    def test_plans(self):
        for level in bench.LEVELS:
            for suite, size in [("smoke",10), ("capacity",144), ("evict",168)]:
                cases = bench.plan(suite, level, 17)
                self.assertEqual(len(cases), size)
                for c in cases:
                    self.assertLess(c["start"]+c["step"], 1024+1)
                    self.assertEqual(c["pressure"]%16, 0)
                    self.assertLessEqual(c["count"]*c["step"], 640 << 20)

    def test_measurement(self):
        c = bench.plan("smoke", "kvd", 17)[0]
        log = "PLAN 5 32 64 5 2048\nSAMPLE 0 10.0 6400\nSAMPLE 1 11 6528\n"
        raw = bench.parse_samples(c, log, 2)
        raw.update(ref={"l2_tx":32}, all={"l2_tx":48})
        r = bench.record(c, raw)
        self.assertEqual(r["downstream_per_load"], .25)
        self.assertEqual(r["ticks_per_load"], 101)
        with self.assertRaises(ValueError):
            bench.parse_samples(c, log, 3)
        with self.assertRaises(ValueError):
            bench.parse_samples(c, log.replace("32 64","32 65"), 2)
        with self.assertRaises(KeyError):
            bench.record(c, dict(raw, ref={}))

    def test_ideal_breakpoints_and_ambiguous_curve(self):
        rows = bench.plan("capacity", "kvd", 17)
        for c in rows:
            # Hypothetical 256 B fixed allocation.
            miss = int(c["count"]>65536//min(c["step"],256))
            c.update(ticks_per_load=100+60*miss, downstream_per_load=miss, mad=1)
        for r in bench.capacity(rows):
            self.assertEqual(r["below_points"],65536//min(r["stride_B"],256))
        for c in rows:
            c.update(ticks_per_load=100,downstream_per_load=0)
        self.assertTrue(all(r["status"]=="insufficient" for r in bench.capacity(rows)))

    def test_controls(self):
        cases = bench.plan("evict", "kvd", 17, pressure_pct=[100])
        for c in cases:
            linked = c["start"]+c["step"]<256
            hit = c["refresh"] and (not c["target"] or linked)
            c.update(ticks_per_load=90 if hit else 150, mad=1)
        out = bench.eviction(cases)
        for r in out:
            self.assertEqual(r["status"]=="peer_signal", r["peer_offset_B"]<256)
        self.assertEqual(bench.eviction(cases[:3])[0]["status"], "missing_arm")
        for c in cases:
            c["ticks_per_load"]=90
        self.assertTrue(all(r["status"]=="no_anchor_contrast" for r in bench.eviction(cases)))

    def test_mock_collection_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"probe").write_bytes(b"dummy")
            bench.save(root/"build.json", {"hashes":bench.hashes(root/"probe")})
            args = SimpleNamespace(out=root/"results", build=root, seed=17,
                                   resume=False, samples=1, acu=True)
            cases = bench.plan("smoke", "kvd", args.seed)
            def fake(cmd, log):
                if log.name=="event.log":
                    n = cmd[3]
                    pre = n if cmd[2]!="evict" else 5*n + cmd[8]
                    return f"PLAN 0 {pre} {n*cmd[7]} 0 1000\nSAMPLE 0 0.5 64000\n"
                if log.name=="acu.log":
                    return "PROFILE_OK"
                if log.name=="export.log":
                    log.with_name("raw.csv").write_text(
                        "Kernel Name,l2__transactions_pipe_l1_mem_global_op_ld.sum\nline_ca,2304\n")
                return ""
            with patch.object(bench, "run", side_effect=fake), patch("builtins.print"):
                bench.collect(args, cases)
                args.resume=True
                bench.collect(args, cases)
                with self.assertRaises(ValueError):
                    bench.collect(args, cases[:1])
            self.assertEqual(json.loads((args.out/"coverage.json").read_text())["complete"],10)
            with (args.out/"points.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),10)
            self.assertTrue(all(float(r["downstream_per_load"])==0 for r in rows))
            self.assertFalse(list(args.out.glob("*/run-1")))

    def test_audit_rejects_scalar_loads(self):
        with self.assertRaises(ValueError):
            bench.audit("smem.ld.b32", "STACK SIZE:0")


if __name__=="__main__":
    unittest.main()
