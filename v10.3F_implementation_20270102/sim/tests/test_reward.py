# -*- coding: utf-8 -*-
"""DS/A0 决定 5：主奖励统一 −1；M4：非法本地动作兜底后 info 记录实际动作。"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as C
from gym_env import EdgeOffloadEnv


class TestReward(unittest.TestCase):
    def test_l1_penalty_one(self):
        self.assertAlmostEqual(C.LEVELS["L1"]["weight"], 1.0)
        env = EdgeOffloadEnv(seed=42, load_mult=1.0, burst_mult=1.0)
        env.reset()
        env.tasks[0].deadline = -1.0     # 强制超期
        _, r, _, _, _ = env.step(1)
        self.assertEqual(r, -1.0)

    def test_executed_action(self):
        env = EdgeOffloadEnv(seed=42, load_mult=1.0, burst_mult=1.0)
        env.reset()
        idx = next(i for i, t in enumerate(env.tasks[:50]) if not t.local_rule_ok)
        env.i = idx
        _, _, _, _, info = env.step(0)   # 非法本地 -> 兜底 edge1
        self.assertEqual(info["executed_action"], 1)


if __name__ == "__main__":
    unittest.main()
