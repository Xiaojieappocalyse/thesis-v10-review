# -*- coding: utf-8 -*-
"""D2-2 / T5：busy_count / busy_frac / pending 语义与受限视图权限。"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env import _Pool, _PoolView
from obs_view import PoolFeat
from policies import _loads


class TestBusyCount(unittest.TestCase):
    def test_pool_counts_and_frac(self):
        p = _Pool(2, "edge1")
        self.assertEqual(p.busy_count(), 0)
        self.assertAlmostEqual(p.busy_frac(), 0.0)
        self.assertEqual(p.pending_count(), 0)
        self.assertEqual(p.load_estimate(), 0.0)
        p.busy = [(10.0, 0, None), (11.0, 1, None)]
        self.assertEqual(p.busy_count(), 2)
        self.assertAlmostEqual(p.busy_frac(), 1.0)
        self.assertAlmostEqual(p.busy_frac() * p.slots, p.busy_count())
        p.pending = [None, None, None]
        self.assertEqual(p.pending_count(), 3)
        self.assertEqual(p.load_estimate(), 5.0)
        self.assertEqual(p.busy_count() + p.pending_count(), 5)

    def test_zero_or_negative_slots_rejected(self):
        for s in (0, -1):
            with self.assertRaises(ValueError):
                _Pool(s, "edge1")

    def test_restricted_view_does_not_expose_hidden_count(self):
        base = _Pool(2, "edge1")
        view = _PoolView(base, PoolFeat(0.5, 1.0, 2.0), now=0.0)
        with self.assertRaises(PermissionError):
            view.busy_count()
        with self.assertRaises(AttributeError):
            view.busy_n()
        self.assertAlmostEqual(view.busy_frac(), 0.5)
        self.assertEqual(view.pending_n(), 1.0)
        self.assertAlmostEqual(view.load_estimate(), 0.5 * 2 + 1.0)

    def test_pending_boundaries_and_loads(self):
        p = _Pool(4, "edge2")
        for pend in (0, 1, 4, 64):
            view = _PoolView(p, PoolFeat(0.25, pend, 3.0), now=0.0)
            self.assertAlmostEqual(view.load_estimate(), 0.25 * 4 + pend)
            self.assertEqual(view.pending_count(), pend)
        # 完美池 _loads 使用整数 busy+pending
        p.busy = [(10.0, 0, None)]
        p.pending = [None, None]
        cloud = _Pool(4, "cloud")
        e_loads, c_load = _loads([p], cloud)
        self.assertEqual(e_loads, [3.0])
        self.assertEqual(c_load, 0.0)


if __name__ == "__main__":
    unittest.main()
