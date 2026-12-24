import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import catalog
import run
import compare
import capture


def pick(*args):
    return run.select(run.parser().parse_args(["list",*args]))


class Suite(unittest.TestCase):
    def test_mhc_single_card_scope(self):
        from types import SimpleNamespace
        calls = []
        @contextlib.contextmanager
        def override(**kw):
            calls.append(kw)
            try:
                yield
            finally:
                calls.pop()

        runtime = SimpleNamespace(get_parallel=lambda: SimpleNamespace(override=override))
        rows = pick("--op", "pre", "--op", "post")
        self.assertEqual(len(rows), 16)
        with patch.dict("sys.modules", {"sglang.srt.runtime_context": runtime}), \
             patch.dict("os.environ", {"WORLD_SIZE": "1"}):
            for row in rows:
                with run._single_card_context(row):
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0]["attn_cp_size"], 1)
                    self.assertEqual(calls[0]["tp_size"], 1)
                    self.assertEqual(calls[0]["tp_group"].world_size, 1)
                self.assertEqual(calls, [])
            with patch.dict("os.environ", {"WORLD_SIZE": "2"}):
                with self.assertRaises(RuntimeError):
                    run._single_card_context(rows[0])
                with run._single_card_context({"op": "sink"}):
                    self.assertEqual(calls, [])

    @unittest.skipUnless(run.importlib.util.find_spec("torch"), "requires torch")
    def test_fp8_boundary_review(self):
        import torch
        from operators import reference, validate
        # One 128-value group exercises both signs at the same FP8 boundary.
        x = torch.zeros(1, 128, dtype=torch.bfloat16)
        x[0, 0] = 0.5078125
        x[0, 1] = 0.5078125 / 65536
        x[0, 2] = -x[0, 1]
        scale = x.float().abs().amax(-1, keepdim=True) * (1 / 448)
        y = (x.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        for model in ("v4", "v41"):
            c = dict(id=model+"__hidden__quant8__t1024", op="quant8",
                     params={"group": 128}, outputs=[[1, 128], [1, 1]])
            inputs = {"x": x}
            expected = reference(c, inputs)
            with self.assertRaises(AssertionError):
                validate(c, (y, scale), expected)
            check = run._validate_replay(c, inputs, (y, scale), expected)
            self.assertEqual(check["fp8_boundary_review"]["original_failures"], 2)
            wrong = y.float()
            wrong[0, 1] = 1 / 512
            extra = y.float()
            extra[0, 3] = 1 / 512
            for case, output, s in [(c, wrong.to(y.dtype), scale), (c, extra.to(y.dtype), scale),
                                     (c, y, scale*2), (c, y, expected[0][1]),
                                     (dict(c, id=model+"__hidden__quant8__t256"), y, scale)]:
                with self.assertRaises(AssertionError):
                    run._validate_replay(case, inputs, (output, s), expected)

    def test_catalog(self):
        rows = pick()
        self.assertEqual(len({c["id"] for c in rows}),486)
        self.assertEqual(len(rows),486)
        for c in rows:
            self.assertEqual(c["tp"],1)
            for dims in list(c["inputs"].values())+c["outputs"]:
                self.assertTrue(all(isinstance(v,int) and v>0 for v in dims))
            if c["op"]=="fp8":
                k,n = c["params"]["k"],c["params"]["n"]
                self.assertEqual(k%128,0)
                self.assertEqual(c["inputs"]["weight_scale"],[(n+127)//128,k//128])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"shapes.csv"
            catalog.write_table(path)
            self.assertEqual(path.read_text(encoding="utf8"),
                             (catalog.HERE/"shapes.csv").read_text(encoding="utf8"))

    def test_sdk_pending(self):
        path = catalog.HERE / "sdk_pending.csv"
        with path.open(encoding="utf8", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 414)
        self.assertEqual(sum(r["reason"] == "conditional" for r in rows), 34)
        self.assertEqual(sum(r["reason"] == "unbound" for r in rows), 380)
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)/"audit"
            buf = io.StringIO()
            args = ["capture.py", "--from-table", str(path), "--out", str(dest), "--dry-run"]
            with patch("sys.argv", args), contextlib.redirect_stdout(buf):
                self.assertEqual(capture.main(), 0)
            ids = [line.split(" --case ")[1].split()[0] for line in buf.getvalue().splitlines()
                   if line.startswith("acu ")]
            self.assertCountEqual(ids, [r["case"] for r in rows])
            self.assertFalse(dest.exists())

    def test_shapes(self):
        rows = {r["id"]:r for r in pick()}
        for k,w in dict(v4__q_b=65536,v41__q_b=32768,qwen__qkv=17408,glm__qkv=6656,
                        kimi__kda_qkvg=49152,kimi__latent_in=3584,qwen__gdn_in_qkvz=20480).items():
            self.assertEqual(rows[k+"__bf16__t32"]["outputs"],[[32,w]])
        for c in pick("--op","sparse"):
            for i,ids in enumerate(catalog.indices(c)):
                self.assertTrue(0<=min(ids) and max(ids)<c["inputs"]["kv"][0])
                self.assertLessEqual(len(ids),c["inputs"]["indices"][-1])
                end=c["params"]["context"]-c["inputs"]["q"][0]+i+1
                self.assertEqual(ids[127],end-1)
                self.assertEqual(len(ids),len(set(ids)))

    def test_selection(self):
        smoke = pick("--suite","smoke")
        self.assertEqual({c["op"] for c in smoke},set(catalog.SYMBOL))
        self.assertEqual({c["model"] for c in smoke},set(catalog.MODELS))
        parts = sum([pick("--shard",f"{i}/8") for i in range(8)],[])
        self.assertCountEqual([r["id"] for r in parts],[r["id"] for r in pick()])
        with self.assertRaises(ValueError):
            pick("--case","missing")

    def test_join_and_failure(self):
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            folder=Path(d)/"measure"
            a=run.parser().parse_args(["run","--out",str(folder),"--samples","3"])
            rows=pick()[:2]
            env=dict(versions={},device=dict(name="test",ordinal=0,cus=39,capability=[8,9]),torch="stub",env={})
            good=dict(status="ok",samples_us=[2,3,4],hot_median_us=3,check={"ok":1},final_check={"ok":1})
            with patch.object(run,"measure",side_effect=[good,ValueError("failed")]):
                self.assertEqual(run.batch(a,rows,env),1)
            with (folder/"summary.csv").open(encoding="utf-8-sig") as f:
                measured={r["case"]:r for r in csv.DictReader(f)}
            self.assertEqual(measured[rows[1]["id"]]["hot_median_us"],"")
            a.resume=True
            with patch.object(run,"measure",return_value=good) as measure:
                self.assertEqual(run.batch(a,rows,env),0)
                measure.assert_called_once()
            r=measured[rows[0]["id"]]
            pred=dict(case=r["case"],case_sha256=r["case_sha256"],gtsim_tile_us=2.4)
            sim,out=Path(d)/"sim.csv",Path(d)/"joined.csv"
            compare.write(sim,[pred])
            self.assertEqual(compare.summarize([folder],out,sim,False),0)
            with out.open(encoding="utf-8-sig") as f:
                self.assertEqual(next(r for r in csv.DictReader(f) if r["gtsim_tile_us"])["accuracy_pct"],"80.0")
            for bad in ([pred,pred],[dict(pred,case_sha256="stale")],[dict(pred,gtsim_tile_us="nan")]):
                compare.write(sim,bad)
                with self.assertRaises(ValueError):
                    compare.summarize([folder],out,sim,False)
            with self.assertRaises(ValueError):
                compare.summarize([folder],out,None,True)


if __name__=="__main__":
    unittest.main()
