import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cache_probe as cp


class CacheProbeTests(unittest.TestCase):
    def test_plans(self):
        all_cases = cp.plan("all")
        self.assertEqual(len(all_cases), 240)
        self.assertEqual({c["id"] for c in all_cases},
                         {c["id"] for suite in cp.SUITES[:-1] for c in cp.plan(suite)})
        for c in all_cases:
            step = 1 if c["stride_words"] == 99 else c["stride_words"]
            self.assertLess(c["start_B"] + 4*(c["unique"]-1)*step + c["delta_B"], 2048)
            self.assertEqual(cp.geometry(c)["unique_B"], c["unique"] * 4)
        self.assertEqual(len({c["kernel"] for c in cp.plan("smoke")}), 12)

    def test_address_sets(self):
        def geom(stride=1, start=0, unique=32):
            return cp.geometry(dict(lanes=32, stride_words=stride, start_B=start, unique=unique))
        self.assertEqual(geom(), geom(99))
        self.assertEqual(geom()["blocks_64B"], 2)
        self.assertEqual(geom(start=4)["blocks_64B"], 3)
        self.assertEqual(geom(stride=16)["blocks_64B"], 32)
        self.assertEqual(geom(unique=1)["blocks_64B"], 1)

    def test_disassemble(self):
        code = ""
        for tag, suffix in cp.POLICIES.items():
            for kind in ("one", "pair"):
                code += f"Disassembly of section .text.kernel.cp_{tag}_{kind}:\n"
                code += f"vmem.ld.b32{suffix} vreg1, [addr]\ns.wait vldcnt(0)\n"
                if kind == "pair":
                    k = ".kp6" if tag.startswith('p') else suffix
                    code += "v.and.b32 vreg3, vreg1, 0x1ff\n"
                    code += f"vmem.ld.b32{k} vreg2, [vreg3]\ns.wait vldcnt(0)\n"
                code += "s.cbr.az done\n"
        self.assertEqual(len(cp.audit(code)), 12)
        for token in ("vldcnt(0)", "vreg1, 0x1ff", ".pref128", "[vreg3]", "vmem.ld"):
            with self.assertRaises(ValueError):
                cp.audit(code.replace(token, "gone", 1))

    def test_infer(self):
        cases = cp.plan("fill")
        for c in cases:
            p = c["policy"]
            if p == "ba":
                continue
            size = {"ca": 32, "cr": 64, "bl": 128}[p]
            a = c["start_B"]
            c[cp.DOWNSTREAM[p]+"_per_group"] = 1 + int(a//size != (a+c["delta_B"])//size)
        self.assertEqual([x["candidate_fill_B"] for x in cp.interpret(cases)], [32, 64, 128])
        for c in cases:
            c["dram_B_per_group"] = 64
            c.pop("llc_B_per_group", None)
            if c["start_B"] > 0:
                c["l2_tx_per_group"] = 1
        self.assertTrue(all(e["status"] == "inconclusive" for e in cp.interpret(cases)))

    def test_raw(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"raw.csv"
            head = "Kernel Name,dram__bytes_read.sum,llc__requests_hit_rate.pct\n"
            row = 'void cp_bl_pair(int),"1,024",--\n'
            path.write_text(head + row)
            self.assertEqual(cp.counters(path, "cp_bl_pair"), {"dram_B": 1024})
            path.write_text(head + row*2)
            with self.assertRaises(ValueError):
                cp.counters(path, "cp_bl_pair")

    def test_smoke_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            b = Path(d)
            (b/"probe").write_bytes(b"stub")
            cp.save(b/"build.json", dict(binary=cp.sha(b/"probe"), source=cp.sha(cp.SRC),
                                         header=cp.sha(cp.HEADER), driver=cp.sha(Path(cp.__file__))))
            args = cp.argparse.Namespace(build=b, out=b/"out", samples=1, seed=1, groups=256,
                                         suite="smoke", acu=True, resume=False)

            def fake(cmd, log):
                if cmd[0] == "acu" and cmd[1] == "-i":
                    dest = Path(cmd[-1])
                    name = dest.parents[1].name.split("-")[0]
                    dest.write_text("Kernel Name,dram__bytes_read.sum\n" + name + ",1000\n")
                return "SAMPLE 0 12.5\nPROFILE_OK\n"

            with patch.object(cp, "run", side_effect=fake), patch("builtins.print"):
                cp.collect(args)
                args.resume = True
                with patch.object(cp, "run", side_effect=AssertionError("unnecessary replay")):
                    cp.collect(args)
                args.seed += 1
                with self.assertRaises(ValueError):
                    cp.collect(args)
            with (args.out/"summary.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 16)
            self.assertEqual(float(rows[0]["dram_B_per_group"]), 1000/256)
            self.assertIn("l2_tx", rows[0]["absent"])


if __name__ == "__main__":
    unittest.main()
