# -*- coding: utf-8 -*-
"""T1/T4/T5/T6：obs_view 与 LoadView 的因果特征、噪声、老化、布局。"""
import os
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator import Task
from obs_view import (PoolFeat, Chain, feat_at, feat_from_pool,
                      apply_noise, build_obs_vector)
from load_view import LoadView
from env import _Pool


def _task(tid=0, type_key="alarm", arrival=0.0, output=60, deadline=5.0, local=True):
    return Task(tid=tid, type_key=type_key, arrival=arrival, data_bytes=10000,
                input_tokens=300, output_tokens=output, deadline=deadline,
                level="L1" if type_key != "qa" else "L2", local_rule_ok=local,
                tf1=1.0, tf2=1.0, cloud_net=1.0, output_est=float(output))


class TestFeat(unittest.TestCase):
    def test_chain_vs_pool(self):
        # 槽位 1：任务 A 0–10 在跑；任务 B 5 到达、排队到 10–20
        pool = _Pool(1, "edge1")
        pool.busy = [(10.0, 0, _task(0))]
        pool.pending = [_task(1, arrival=5.0)]
        ch = Chain()
        ch.add(0.0, 0.0, 10.0)
        ch.add(5.0, 10.0, 20.0)
        now = 5.0
        a = feat_from_pool(pool, now)
        b = feat_at([ch], now)
        self.assertAlmostEqual(a.busy_frac, b.busy_frac)
        self.assertAlmostEqual(a.pending, b.pending)
        self.assertAlmostEqual(a.min_avail_rel, b.min_avail_rel)
        self.assertAlmostEqual(a.min_avail_rel, 5.0)

    def test_noise_semantics(self):
        rng = random.Random(0)
        f = apply_noise(PoolFeat(1.0, 0.0, 10.0), rng, 0.3)
        self.assertGreaterEqual(f.busy_frac, 0.7)
        self.assertLessEqual(f.busy_frac, 1.0)
        self.assertEqual(f.pending, 0.0)
        self.assertGreaterEqual(f.min_avail_rel, 7.0)
        self.assertLessEqual(f.min_avail_rel, 13.0)
        z = apply_noise(PoolFeat(0.0, 0.0, 0.0), random.Random(1), 0.3)
        self.assertEqual((z.busy_frac, z.pending, z.min_avail_rel), (0.0, 0.0, 0.0))

    def test_aging(self):
        v = LoadView(delay_s=0.0, noise=0.0, rng=random.Random(0))
        v.record(0.0, {"edge1": PoolFeat(0, 0, 0), "edge2": PoolFeat(0, 0, 0),
                       "cloud": PoolFeat(0, 0, 0)})
        v.record(10.0, {"edge1": PoolFeat(1, 0, 10), "edge2": PoolFeat(0, 0, 0),
                        "cloud": PoolFeat(0, 0, 0)})
        f = v.query(15.0)["edge1"]
        self.assertAlmostEqual(f.min_avail_rel, 5.0)

    def test_obs_vector(self):
        t = _task()
        feats = {"edge1": PoolFeat(0.5, 1, 2), "edge2": PoolFeat(0, 0, 0),
                 "cloud": PoolFeat(0.25, 0, 4)}
        o = build_obs_vector(t, feats, mask_tf=False, progress=0.25)
        self.assertEqual(o.shape, (18,))
        self.assertAlmostEqual(float(o[17]), 0.25)
        self.assertAlmostEqual(float(o[9]), 0.2)   # 2/10
        self.assertAlmostEqual(float(o[15]), 0.5)  # tf1=1.0 -> 0.5
        o2 = build_obs_vector(t, feats, mask_tf=True, progress=0.25)
        self.assertAlmostEqual(float(o2[15]), 0.5)
        self.assertAlmostEqual(float(o2[16]), 0.5)


if __name__ == "__main__":
    unittest.main()
