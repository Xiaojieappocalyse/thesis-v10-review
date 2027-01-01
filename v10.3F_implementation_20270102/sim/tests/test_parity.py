# -*- coding: utf-8 -*-
"""T1/T2 同动作序列：gym 完美观测 vs 事件仿真 build_obs 逐维 parity。"""
import os
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as C
from generator import generate
from env import Simulator
from gym_env import EdgeOffloadEnv
from eval_ppo import build_obs
from obs_view import Chain
from load_view import LoadView


class TestParity(unittest.TestCase):
    def test_perfect_obs_parity(self):
        tasks = generate(42 * 1000, load_mult=1.0, burst_mult=1.0)
        actions = []
        sim_obs = []

        def choose(task, edges, cloud):
            sim_obs.append(build_obs(task, edges, cloud))
            if task.local_rule_ok and task.tid % 5 == 0:
                a = 0
            else:
                a = 1 + task.tid % 3
            actions.append(a)
            return ("local", "edge1", "edge2", "cloud")[a]

        Simulator().run(tasks, choose)

        env = EdgeOffloadEnv(seed=42, load_mult=1.0, burst_mult=1.0)
        env.reset()
        env.tasks = tasks
        env.i = 0
        env.edge_avail = [np.zeros(k) for k in C.EDGE_SLOTS]
        env.cloud_avail = np.zeros(C.CLOUD_SLOTS)
        env.chains = {"edge1": [Chain() for _ in range(C.EDGE_SLOTS[0])],
                      "edge2": [Chain() for _ in range(C.EDGE_SLOTS[1])],
                      "cloud": [Chain() for _ in range(C.CLOUD_SLOTS)]}
        env._events = []
        env.view = None

        self.assertEqual(len(sim_obs), len(tasks))
        for k, a in enumerate(actions):
            np.testing.assert_allclose(env._obs(), sim_obs[k], rtol=0, atol=1e-6,
                                       err_msg=f"obs mismatch at step {k}")
            env.step(a)

    def test_restricted_obs_parity(self):
        tasks = generate(42 * 1000, load_mult=1.0, burst_mult=1.0)
        actions = []
        sim_obs = []

        def choose(task, edges, cloud):
            sim_obs.append(build_obs(task, edges, cloud))
            if task.local_rule_ok and task.tid % 5 == 0:
                a = 0
            else:
                a = 1 + task.tid % 3
            actions.append(a)
            return ("local", "edge1", "edge2", "cloud")[a]

        Simulator().run(tasks, choose, load_view=LoadView(5.0, 0.3, rng=random.Random(123)))

        env = EdgeOffloadEnv(seed=42, load_mult=1.0, burst_mult=1.0)
        env.reset()
        env.tasks = tasks
        env.i = 0
        env.edge_avail = [np.zeros(k) for k in C.EDGE_SLOTS]
        env.cloud_avail = np.zeros(C.CLOUD_SLOTS)
        env.chains = {"edge1": [Chain() for _ in range(C.EDGE_SLOTS[0])],
                      "edge2": [Chain() for _ in range(C.EDGE_SLOTS[1])],
                      "cloud": [Chain() for _ in range(C.CLOUD_SLOTS)]}
        env._events = []
        env.view = LoadView(5.0, 0.3, rng=random.Random(123))

        self.assertEqual(len(sim_obs), len(tasks))
        obs = env._obs()
        for k, a in enumerate(actions):
            np.testing.assert_allclose(obs, sim_obs[k], rtol=0, atol=1e-6,
                                       err_msg=f"restricted obs mismatch at step {k}")
            obs, _, _, _, _ = env.step(a)


if __name__ == "__main__":
    unittest.main()
