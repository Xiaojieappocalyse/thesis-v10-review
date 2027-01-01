# -*- coding: utf-8 -*-
"""T7：模型 obs_meta 缺失/版本不符必须报错。"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval_ppo import make_ppo_policy
from obs_view import OBS_VERSION


class Dummy:
    obs_meta = {"obs_version": OBS_VERSION, "mask_tf": False}

    def predict(self, obs, action_masks=None, deterministic=True):
        return 1, None


class TestModelMeta(unittest.TestCase):
    def test_ok(self):
        self.assertTrue(callable(make_ppo_policy(Dummy())))

    def test_missing(self):
        class Bad:
            obs_meta = None
        with self.assertRaises(RuntimeError):
            make_ppo_policy(Bad())

    def test_version(self):
        class Bad:
            obs_meta = {"obs_version": "18a", "mask_tf": False}
        with self.assertRaises(RuntimeError):
            make_ppo_policy(Bad())


if __name__ == "__main__":
    unittest.main()
