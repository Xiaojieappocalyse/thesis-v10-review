# -*- coding: utf-8 -*-
"""v10.3-F 26D 观测单元测试（基础 18D 不变 + 8 新维）。"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator import Task
from obs_view import PoolFeat, build_obs_vector
from load_state_model import StateSnapshot
from obs_v103f import (OBS_VERSION_V103F, OBS_DIM_V103F, OBS_SCHEMA_V103F,
                       build_obs_vector_v103f, pending_norm, scenario_obs_state)
from load_state_model import RunStateModel


def _task(tid=0, type_key="alarm", arrival=0.0, output=60, deadline=5.0,
          local=True, cloud_allowed=False, edge_allowed=(True, True)):
    return Task(tid=tid, type_key=type_key, arrival=arrival, data_bytes=10000,
                input_tokens=300, output_tokens=output, deadline=deadline,
                level="L1" if type_key != "qa" else "L2", local_rule_ok=local,
                tf1=1.0, tf2=1.0, cloud_net=1.0, output_est=float(output),
                zone="production" if not cloud_allowed else "management",
                cloud_allowed=cloud_allowed, edge_allowed=edge_allowed)


class TestObs26D(unittest.TestCase):
    def setUp(self):
        self.feats = {
            "edge1": PoolFeat(0.5, 1, 2),
            "edge2": PoolFeat(0.0, 2, 0),
            "cloud": PoolFeat(0.25, 4, 4),
        }

    def test_schema_and_shape(self):
        self.assertEqual(OBS_VERSION_V103F, "26d-v10.3F")
        self.assertEqual(OBS_DIM_V103F, 26)
        self.assertEqual(len(OBS_SCHEMA_V103F), 26)
        self.assertEqual([d["dim"] for d in OBS_SCHEMA_V103F], list(range(1, 27)))
        t = _task()
        st = StateSnapshot(t=0.0, load_index=0.5, grid_load_level=1,
                           fault_state=1, state="abnormal")
        o = build_obs_vector_v103f(t, self.feats, state=st, progress=0.25)
        self.assertEqual(o.shape, (26,))
        self.assertFalse(np.isnan(o).any())

    def test_base18_unchanged_and_new_dims(self):
        t = _task(cloud_allowed=False)
        st = StateSnapshot(t=0.0, load_index=0.5, grid_load_level=1,
                           fault_state=1, state="abnormal")
        base = build_obs_vector(t, self.feats, mask_tf=False, progress=0.25)
        o = build_obs_vector_v103f(t, self.feats, state=st, progress=0.25,
                                   scenario="E4")
        np.testing.assert_allclose(o[:18], base, rtol=0, atol=1e-7)
        self.assertAlmostEqual(float(o[18]), 0.5, places=6)          # 1/(1+1)
        self.assertAlmostEqual(float(o[19]), 2.0 / 3.0, places=6)    # 2/(1+2)
        self.assertAlmostEqual(float(o[20]), 4.0 / 5.0, places=6)    # 4/(1+4)
        self.assertEqual(list(o[21:24]), [0.0, 1.0, 0.0])            # mid one-hot
        self.assertEqual(float(o[24]), 1.0)                           # fault
        self.assertEqual(float(o[25]), 0.0)                           # cloud not allowed

    def test_e4_neutral_overrides_cloud_only(self):
        t = _task(cloud_allowed=False, edge_allowed=(False, True))
        st = StateSnapshot(t=0.0, load_index=0.5, grid_load_level=1,
                           fault_state=1, state="abnormal")
        o_e4 = build_obs_vector_v103f(t, self.feats, state=st, scenario="E4")
        o_neu = build_obs_vector_v103f(t, self.feats, state=st,
                                       scenario="E4-neutral")
        np.testing.assert_allclose(o_e4[:25], o_neu[:25], rtol=0, atol=1e-7)
        self.assertEqual(float(o_e4[25]), 0.0)
        self.assertEqual(float(o_neu[25]), 1.0)

    def test_one_hot_levels(self):
        t = _task(cloud_allowed=True)
        for lvl, expected in enumerate(([1, 0, 0], [0, 1, 0], [0, 0, 1])):
            st = StateSnapshot(t=0.0, load_index=0.1 * lvl, grid_load_level=lvl,
                               fault_state=0, state="normal")
            o = build_obs_vector_v103f(t, self.feats, state=st)
            self.assertEqual(list(o[21:24]), [float(x) for x in expected])

    def test_pending_norm_bounds(self):
        self.assertEqual(pending_norm(0), 0.0)
        self.assertLess(pending_norm(64), 1.0)
        self.assertGreater(pending_norm(64), pending_norm(16))

    def test_scenario_state_constant_vs_model(self):
        model = RunStateModel(seed=42)
        low = scenario_obs_state("E0", model, 0.0)
        self.assertEqual((low.grid_load_level, low.fault_state), (0, 0))
        e4 = scenario_obs_state("E4", model, 0.0)
        self.assertEqual((e4.grid_load_level, e4.fault_state),
                         (model.at(0.0).grid_load_level, model.at(0.0).fault_state))


if __name__ == "__main__":
    unittest.main()
