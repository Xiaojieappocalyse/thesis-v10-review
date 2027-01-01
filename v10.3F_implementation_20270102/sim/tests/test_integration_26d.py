# -*- coding: utf-8 -*-
"""D2-1 / T1：26D schema、真实 Gym 全链路、mask 回退与 PPO 元数据拒绝。"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator import Task
from gym_env_v103f import EdgeOffloadEnvV103F, SCENARIOS
from obs_v103f import (OBS_VERSION_V103F, OBS_DIM_V103F, OBS_SCHEMA_HASH,
                       load_obs_schema, obs_schema_hash, validate_obs_meta)
from eval_v103f import make_ppo_policy_v103f


class DummyModel:
    def __init__(self, meta):
        self.obs_meta = meta
    def predict(self, obs, action_masks=None, deterministic=True):
        legal = np.flatnonzero(action_masks)
        return int(legal[0]), None


class TestSchema(unittest.TestCase):
    def test_schema_contract(self):
        schema = load_obs_schema()
        self.assertEqual(schema["dim"], OBS_DIM_V103F)
        self.assertEqual([d["dim"] for d in schema["dims"]], list(range(1, 27)))
        self.assertEqual(obs_schema_hash(), OBS_SCHEMA_HASH)
        self.assertEqual(len({d["name"] for d in schema["dims"]}), 26)
        self.assertTrue(all(not d["future_info"] for d in schema["dims"]))

    def test_meta_validation(self):
        good = {"obs_version": OBS_VERSION_V103F, "obs_schema_hash": OBS_SCHEMA_HASH}
        self.assertTrue(validate_obs_meta(good))
        with self.assertRaises(RuntimeError):
            validate_obs_meta(None)
        with self.assertRaises(RuntimeError):
            validate_obs_meta({"obs_version": "18b", "obs_schema_hash": OBS_SCHEMA_HASH})
        with self.assertRaises(RuntimeError):
            validate_obs_meta({"obs_version": OBS_VERSION_V103F, "obs_schema_hash": "bad"})
        with self.assertRaises(RuntimeError):
            validate_obs_meta({"obs_version": OBS_VERSION_V103F})


class TestEnvIntegration(unittest.TestCase):
    def test_all_scenarios_full_episode_shapes(self):
        for sc in SCENARIOS:
            env = EdgeOffloadEnvV103F(seed=42, load_mult=0.5, burst_mult=1.0, scenario=sc)
            obs, info = env.reset()
            self.assertEqual(obs.shape, (26,))
            self.assertEqual(obs.dtype, np.float32)
            self.assertEqual(info["obs_schema_hash"], OBS_SCHEMA_HASH)
            done = False
            n = 0
            while not done and n < 4000:
                mask = env.action_masks()
                legal = np.flatnonzero(mask)
                a = int(legal[0]) if len(legal) else 0
                obs, r, term, trunc, info = env.step(a)
                self.assertEqual(obs.shape, (26,), f"{sc} step {n}")
                done = term or trunc
                n += 1
            self.assertTrue(done, f"{sc} did not finish")
            self.assertEqual(obs.shape, (26,), "terminal obs must be 26D")
            np.testing.assert_array_equal(obs, np.zeros(26, dtype=np.float32))

    def _task(self, local=False, cloud=False, edge=(True, True)):
        return Task(tid=0, type_key="alarm", arrival=0.0, data_bytes=10000,
                    input_tokens=300, output_tokens=60, deadline=5.0,
                    level="L1", local_rule_ok=local, cloud_allowed=cloud,
                    edge_allowed=edge)

    def test_illegal_action_forces_recorded_fallback(self):
        env = EdgeOffloadEnvV103F(seed=1, scenario="E4", tasks_override=[self._task(local=True, cloud=False)])
        obs, _ = env.reset()
        self.assertEqual(obs.shape, (26,))
        self.assertEqual(env.action_masks().tolist(), [True, True, True, False])
        obs, r, term, trunc, info = env.step(3)  # cloud illegal
        self.assertEqual(info["requested_action"], 3)
        self.assertTrue(info["forced_fallback"])
        self.assertEqual(info["rejection_reason"], "illegal_requested_action")
        self.assertNotEqual(info["executed_action"], 3)
        self.assertFalse(term)
        self.assertTrue(trunc)

    def test_no_legal_action_is_unserved(self):
        env = EdgeOffloadEnvV103F(seed=1, scenario="E4",
                                  tasks_override=[self._task(local=False, cloud=False, edge=(False, False))])
        env.reset()
        self.assertEqual(env.action_masks().tolist(), [False, False, False, False])
        obs, r, term, trunc, info = env.step(0)
        self.assertTrue(info["unserved"])
        self.assertEqual(info["executed_action"], -1)
        self.assertEqual(info["rejection_reason"], "no_legal_action")
        self.assertEqual(obs.shape, (26,))

    def test_missing_cloud_allowed_raises_in_e4(self):
        t = self._task(local=True, cloud=None)
        env = EdgeOffloadEnvV103F(seed=1, scenario="E4", tasks_override=[t])
        with self.assertRaises(ValueError):
            env.reset()

    def test_ppo_v103f_rejects_old_meta(self):
        good = {"obs_version": OBS_VERSION_V103F, "obs_schema_hash": OBS_SCHEMA_HASH}
        self.assertTrue(callable(make_ppo_policy_v103f(DummyModel(good), scenario="E4")))
        for bad in (None, {"obs_version": "18b", "obs_schema_hash": OBS_SCHEMA_HASH},
                    {"obs_version": OBS_VERSION_V103F, "obs_schema_hash": "bad"}):
            with self.assertRaises(RuntimeError):
                make_ppo_policy_v103f(DummyModel(bad), scenario="E4")


if __name__ == "__main__":
    unittest.main()
