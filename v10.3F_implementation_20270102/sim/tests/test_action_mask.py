# -*- coding: utf-8 -*-
"""v10.3-F 动作掩码单元测试：business/physical/final 分层与 E4-neutral。"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator import Task
from business_mask import (business_mask, physical_mask, final_mask,
                           get_masks, legal_actions, fallback_action)


def _task(local=True, cloud_allowed=True, edge_allowed=(True, True)):
    return Task(tid=0, type_key="alarm", arrival=0.0, data_bytes=10000,
                input_tokens=300, output_tokens=60, deadline=5.0,
                level="L1", local_rule_ok=local,
                cloud_allowed=cloud_allowed, edge_allowed=edge_allowed)


class TestActionMask(unittest.TestCase):
    def test_cloud_blocked_by_business_mask(self):
        t = _task(local=True, cloud_allowed=False)
        b = business_mask(t, "E4")
        p = physical_mask(t)
        f = final_mask(t, "E4")
        np.testing.assert_array_equal(b, [True, True, True, False])
        np.testing.assert_array_equal(p, [True, True, True, True])
        np.testing.assert_array_equal(f, [True, True, True, False])
        self.assertEqual(legal_actions(f), [0, 1, 2])
        self.assertEqual(business_mask(t, "E4-neutral").tolist(),
                         [True, True, True, True])

    def test_local_blocked_by_physical_mask(self):
        t = _task(local=False, cloud_allowed=True)
        f = final_mask(t, "E4")
        np.testing.assert_array_equal(f, [False, True, True, True])
        self.assertEqual(legal_actions(f), [1, 2, 3])
        self.assertEqual(business_mask(t, "E4-neutral").tolist(),
                         [True, True, True, True])
        np.testing.assert_array_equal(final_mask(t, "E4-neutral"),
                                      [False, True, True, True])

    def test_edge_policy_mask_and_neutral(self):
        t = _task(local=False, cloud_allowed=False, edge_allowed=(False, True))
        np.testing.assert_array_equal(business_mask(t, "E1"),
                                      [True, False, True, False])
        np.testing.assert_array_equal(final_mask(t, "E1"),
                                      [False, False, True, False])
        self.assertEqual(legal_actions(final_mask(t, "E1")), [2])
        # E4-neutral 只关安全域业务限制：edge_allowed/cloud_allowed 都放开，physical 保留
        np.testing.assert_array_equal(final_mask(t, "E4-neutral"),
                                      [False, True, True, True])

    def test_e0_e3_cloud_open(self):
        t = _task(local=False, cloud_allowed=False)
        for sc in ("E0", "E3"):
            np.testing.assert_array_equal(business_mask(t, sc),
                                          [True, True, True, True])
            np.testing.assert_array_equal(final_mask(t, sc),
                                          [False, True, True, True])

    def test_no_legal_action_is_explicit(self):
        mask = np.array([False, False, False, False], dtype=bool)
        self.assertEqual(legal_actions(mask), [])
        self.assertIsNone(fallback_action(mask, fallback=1))

    def test_fallback_does_not_silently_use_cloud(self):
        t = _task(local=False, cloud_allowed=False, edge_allowed=(True, True))
        f = final_mask(t, "E4")
        # fallback=3(cloud) 非法 → 取第一个合法动作 edge1(1)，调用方须记 forced_fallback
        self.assertEqual(fallback_action(f, fallback=3), 1)
        self.assertEqual(fallback_action(f, fallback=2), 2)

    def test_get_masks_and_invalid_scenario(self):
        t = _task(local=True, cloud_allowed=False)
        m = get_masks(t, "E4")
        self.assertEqual(set(m), {"business_mask", "physical_mask", "final_mask"})
        np.testing.assert_array_equal(m["final_mask"],
                                      m["business_mask"] & m["physical_mask"])
        with self.assertRaises(ValueError):
            business_mask(t, "E2")


if __name__ == "__main__":
    unittest.main()
