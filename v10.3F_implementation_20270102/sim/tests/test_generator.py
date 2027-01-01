# -*- coding: utf-8 -*-
"""T8/T10：deadline 复核表、有效区间均匀采样、P0-7 整体缩放。"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as C
import generator as G


class TestDeadline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        G._apply_deadline_rule()

    def test_table(self):
        tab = G.deadline_table()
        self.assertAlmostEqual(tab["alarm"]["lb_nonlocal"], 1.499, places=3)
        self.assertAlmostEqual(tab["alarm"]["floor_nonlocal"], 2.248, places=3)
        self.assertEqual(tab["alarm"]["range_local_ok"], [2.0, 5.0])
        self.assertAlmostEqual(tab["alarm"]["range_nonlocal"][0], 2.248, places=3)
        self.assertEqual(tab["alarm"]["range_nonlocal"][1], 5.0)
        self.assertAlmostEqual(tab["inspection"]["range"][0], 5.616, places=3)
        self.assertAlmostEqual(tab["inspection"]["range"][1], 7.0, places=3)
        self.assertAlmostEqual(tab["qa"]["range"][0], 20.0, places=3)

    def test_uniform_and_feasible(self):
        tasks = G.generate(1, load_mult=2.5, burst_mult=3.0)
        for t in tasks:
            floor = C.DEADLINE_FLOOR[(t.type_key, bool(t.local_rule_ok))]
            self.assertGreaterEqual(t.deadline + 1e-9, floor)
            lo, hi = C.DEADLINE_RANGE_BY_LOCAL[(t.type_key, bool(t.local_rule_ok))]
            self.assertGreaterEqual(t.deadline + 1e-9, lo)
            self.assertLessEqual(t.deadline, hi + 1e-9)
        # 非本地 alarm 的有效区间是 [2.248,5]，且不应有点质量
        nl = [t.deadline for t in tasks if t.type_key == "alarm" and not t.local_rule_ok]
        self.assertTrue(nl)
        self.assertGreater(min(nl), 2.2479)
        self.assertLessEqual(max(nl), 5.0)

    def test_scale(self):
        a = G.generate(7, load_mult=3.0, burst_mult=3.0, deadline_scale=1.0)
        b = G.generate(7, load_mult=3.0, burst_mult=3.0, deadline_scale=0.7)
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertAlmostEqual(y.deadline / x.deadline, 0.7, places=9)
            # 非 deadline 字段逐位不变
            self.assertEqual(x.data_bytes, y.data_bytes)
            self.assertEqual(x.input_tokens, y.input_tokens)
            self.assertEqual(x.output_tokens, y.output_tokens)
            self.assertEqual(x.local_rule_ok, y.local_rule_ok)


if __name__ == "__main__":
    unittest.main()
