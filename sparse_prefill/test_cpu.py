"""Offline checks only. They never invoke a PPU kernel."""
import unittest

import torch

from bench import CONTRACT, SEED, accuracy, case_for, operators, reference, summarize, validate_inputs


class Offline(unittest.TestCase):
    def test_residency_control(self):
        r = dict(control_equal=True, onebank_max_ctas_per_cu=2,
                 onebank160_max_ctas_per_cu=1, onebank=dict(hot_median_us=12, vs_official=.75),
                 onebank160=dict(hot_median_us=18))
        summarize(r)
        self.assertTrue(r["control_valid"])
        self.assertEqual(r["speedup_1_to_2"], 1.5)
        for key, value in (("onebank_max_ctas_per_cu", 1), ("onebank160_max_ctas_per_cu", 2),
                           ("control_equal", False)):
            invalid = dict(r, **{key: value})
            summarize(invalid)
            self.assertFalse(invalid["control_valid"])
            self.assertIsNone(invalid["speedup_1_to_2"])

    def test_suite_cases(self):
        cpu = torch.device("cpu")
        for size in CONTRACT:
            x = operators.make_inputs(case_for(size), cpu, SEED)
            validate_inputs(x, size, cpu)
            x["lengths"][0] = 127
            with self.assertRaises(ValueError):
                validate_inputs(x, size, cpu)
            x["lengths"][0] = 128
            x["indices"][-1, 0, -1] = 8192
            with self.assertRaises(ValueError):
                validate_inputs(x, size, cpu)

    def test_sink_and_index_order(self):
        # Only the last two KV records are used. A zero sink contributes one
        # more unit to the output denominator, but not to max or LSE.
        y, top, lse = reference(torch.zeros(1, 1, 2), torch.tensor([[11., 7.], [6., 3.], [0., 6.]]),
                                torch.tensor([[2, 1]]), torch.zeros(1), 1.)
        torch.testing.assert_close(y, torch.tensor([[[2., 3.]]]))
        torch.testing.assert_close(top, torch.zeros(1, 1))
        torch.testing.assert_close(lse, torch.tensor([[2.]]).log())

    def test_full_check(self):
        c = case_for(128)
        x = operators.make_inputs(c, torch.device("cpu"), SEED)
        scale = c["params"]["scale"]
        y, top, lse = reference(x["q"].float(), x["kv"][:, 0].float(),
                                  x["indices"][:, 0], x["sink"], scale)
        y = y.bfloat16()
        # Cross-check against the existing independent single-query implementation.
        want, (rows, _) = operators.reference(c, x)
        torch.testing.assert_close(y[rows].float(), want[0], atol=.003, rtol=.025)
        got = (y.clone(), top, lse)
        self.assertFalse(any(t["mismatches"] for t in accuracy(x, (y,), got, scale).values()))
        self.assertIn("carry_vs_official", accuracy(x, (y,), got, scale, "carry"))
        got[0][-1, -1, -1] = float("nan")
        top[1, 1] += 1.
        stats = accuracy(x, (y,), got, scale)
        self.assertEqual(stats["onebank_vs_cpu"]["nonfinite"], 1)
        self.assertEqual(stats["onebank_vs_official"]["mismatches"], 1)
        self.assertEqual(stats["max_vs_cpu"]["mismatches"], 1)


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
