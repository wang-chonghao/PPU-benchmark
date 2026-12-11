import unittest
from gemm_calibration import aiu_l2


class PolicyTest(unittest.TestCase):
    def test_pair(self):
        line = "  tail call void @llvm.ppu.vmem.aiu.ld.tsm.tile(i32 8, i32 1, i32 1) #20\n"
        ir = line * 4 + "declare void @unrelated(i32 1, i32 1)\n"
        self.assertEqual(aiu_l2.change_policy(ir, 1), ir)
        variant = aiu_l2.change_policy(ir, 6)
        self.assertEqual(variant.count("i32 6, i32 1)"), 4)
        self.assertEqual(variant.splitlines()[-1], ir.splitlines()[-1])
        for unsupported in (line * 3, line * 5, variant):
            with self.assertRaises(ValueError):
                aiu_l2.change_policy(unsupported, 6)

    def test_dump(self):
        dump = "  130: 81 02 02 3c 01 00 80 cf  \tvmem.aiu.ld.tsm.kp6.pref128\tsreg4\n"
        self.assertEqual(aiu_l2.instructions(dump), ["vmem.aiu.ld.tsm.kp6.pref128\tsreg4"])
