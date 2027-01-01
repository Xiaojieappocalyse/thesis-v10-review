# -*- coding: utf-8 -*-
"""v10.3-F 运行状态模型单元测试。"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from load_state_model import (RunStateModel, StateSnapshot, synthetic_load_index,
                              load_level_from_index, state_label, F_LOAD, F_FAULT)


class TestStateModel(unittest.TestCase):
    def test_load_index_and_levels(self):
        self.assertAlmostEqual(synthetic_load_index(0.0), 0.80, places=2)
        self.assertGreater(synthetic_load_index(0.0), synthetic_load_index(3600.0))
        self.assertEqual(load_level_from_index(0.10), 0)
        self.assertEqual(load_level_from_index(0.50), 1)
        self.assertEqual(load_level_from_index(0.80), 2)
        self.assertEqual(state_label(0, 0), "normal")
        self.assertEqual(state_label(2, 0), "busy")
        self.assertEqual(state_label(0, 1), "abnormal")

    def test_deterministic_timeline(self):
        a = RunStateModel(seed=42)
        b = RunStateModel(seed=42)
        self.assertEqual(a.snapshots, b.snapshots)
        self.assertEqual(len(a), 121)  # 7200/60 + 1
        self.assertEqual(a.at(-5).t, a.at(0.0).t)
        self.assertEqual(a.at(999999).t, a.at(7200.0).t)

    def test_state_values_and_multiplier(self):
        m = RunStateModel(seed=42)
        levels = {s.grid_load_level for s in m.snapshots}
        self.assertEqual(levels, {0, 1, 2})
        for s in m.snapshots:
            self.assertIn(s.fault_state, (0, 1))
            self.assertEqual(s.state, state_label(s.grid_load_level, s.fault_state))
            self.assertAlmostEqual(s.arrival_multiplier,
                                   F_LOAD[s.grid_load_level] * F_FAULT[s.fault_state])
        low = StateSnapshot(t=0, load_index=0.1, grid_load_level=0,
                            fault_state=0, state="normal")
        high_fault = StateSnapshot(t=0, load_index=0.8, grid_load_level=2,
                                   fault_state=1, state="abnormal")
        self.assertEqual(low.arrival_multiplier, 1.0)
        self.assertEqual(high_fault.arrival_multiplier, 5.0)

    def test_fault_process_occurs_in_horizon(self):
        # 用确定性参数验证故障段机制（默认参数下某些 seed 可能恰好无故障）
        m = RunStateModel(seed=42, p_fault_enter=1.0, p_fault_exit=0.0)
        self.assertTrue(any(s.fault_state == 1 for s in m.snapshots))


if __name__ == "__main__":
    unittest.main()
