# -*- coding: utf-8 -*-
"""Day 4-A P0-5：合法 26D DQN checkpoint 保存/加载/predict 与 metadata 一致性。"""
import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv

from generator import Task
from gym_env_v103f import EdgeOffloadEnvV103F
from obs_v103f import OBS_DIM_V103F, OBS_VERSION_V103F, OBS_SCHEMA_HASH
from evaluate_v103f import load_dqn_v103f


def _task(tid):
    return Task(tid=tid, type_key="alarm", arrival=float(tid), data_bytes=10000,
                input_tokens=300, output_tokens=60, deadline=5.0, level="L1",
                local_rule_ok=True, cloud_allowed=False, output_est=60.0)


class TestValidCheckpointRoundtrip(unittest.TestCase):
    def test_valid_26d_checkpoint_roundtrip(self):
        tasks = [_task(0), _task(1), _task(2)]
        env = EdgeOffloadEnvV103F(seed=1, scenario="E4", tasks_override=tasks)
        vec = DummyVecEnv([lambda: env])
        model = DQN("MlpPolicy", vec, buffer_size=100, learning_starts=2,
                    batch_size=2, train_freq=1, gradient_steps=1,
                    target_update_interval=5, policy_kwargs=dict(net_arch=[16, 16]),
                    seed=1, verbose=0)
        model.learn(total_timesteps=4)
        mp = "tests/_qa_26d_dqn.zip"
        meta = "tests/_qa_26d_dqn.meta.json"
        try:
            model.save(mp)
            with open(meta, "w", encoding="utf-8") as f:
                json.dump({"obs_meta": {"obs_version": OBS_VERSION_V103F,
                                        "obs_schema_hash": OBS_SCHEMA_HASH}}, f)
            loaded = load_dqn_v103f(mp, meta)
            self.assertEqual(tuple(loaded.observation_space.shape), (OBS_DIM_V103F,))
            obs = vec.reset()
            action, _ = loaded.predict(obs, deterministic=True)
            self.assertIn(int(action[0]), (0, 1, 2, 3))
            # schema hash 不一致必须拒绝
            with open(meta, "w", encoding="utf-8") as f:
                json.dump({"obs_meta": {"obs_version": OBS_VERSION_V103F,
                                        "obs_schema_hash": "bad"}}, f)
            with self.assertRaises(RuntimeError):
                load_dqn_v103f(mp, meta)
        finally:
            if os.path.exists(mp):
                os.remove(mp)
            if os.path.exists(meta):
                os.remove(meta)


if __name__ == "__main__":
    unittest.main()
