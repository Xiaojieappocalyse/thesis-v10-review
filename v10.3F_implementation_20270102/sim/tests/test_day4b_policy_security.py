# -*- coding: utf-8 -*-
"""Day 4-B B3：PolicyContext 快照不可泄漏原始对象 + Runner 身份绑定测试。"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator import Task
from env import _Pool
from load_state_model import RunStateModel
from policy_context import (GuardedTask, GuardedPool, PolicyContext,
                            guard_decision, register_test_policy, require_guarded)
from policies_v103f import make_policies_v103f, make_b3_policies_v103f
from scenario_runner_v103f import run_policy_v103f
from eval_v103f import make_ppo_policy_v103f, make_dqn_policy_v103f
from obs_v103f import OBS_VERSION_V103F, OBS_SCHEMA_HASH


def _task():
    return Task(tid=0, type_key="alarm", arrival=0.0, data_bytes=10000,
                input_tokens=300, output_tokens=60, deadline=5.0, level="L1",
                local_rule_ok=True, cloud_allowed=False, edge_allowed=[True, True],
                output_est=60.0)


class TestNoRawReference(unittest.TestCase):
    def setUp(self):
        self.t = _task()
        self.edges = [_Pool(1, "edge1"), _Pool(2, "edge2")]
        self.cloud = _Pool(4, "cloud")
        self.gt, self.ge, self.gc = guard_decision("Greedy", self.t, self.edges, self.cloud)

    def test_no_raw_task_reference(self):
        self.assertIsInstance(self.gt, GuardedTask)
        with self.assertRaises((AttributeError, PermissionError)):
            _ = self.gt.__dict__
        with self.assertRaises((TypeError, PermissionError)):
            vars(self.gt)
        with self.assertRaises(AttributeError):
            object.__getattribute__(self.gt, "_task")
        with self.assertRaises(PermissionError):
            _ = self.gt._task
        self.assertFalse(any(s == "_task" for s in getattr(GuardedTask, "__slots__", ())))

    def test_no_raw_pool_reference(self):
        gp = self.ge[0]
        self.assertIsInstance(gp, GuardedPool)
        with self.assertRaises((AttributeError, PermissionError)):
            _ = gp.__dict__
        with self.assertRaises((TypeError, PermissionError)):
            vars(gp)
        with self.assertRaises(AttributeError):
            object.__getattribute__(gp, "_pool")
        with self.assertRaises(PermissionError):
            _ = gp._pool
        with self.assertRaises(PermissionError):
            gp.busy_count()

    def test_no_dict_escape_and_nested_mutation(self):
        with self.assertRaises((AttributeError, PermissionError)):
            _ = self.gt.__dict__
        # edge_allowed 是快照 tuple，不共享原始 list
        self.assertIsInstance(self.gt.edge_allowed, tuple)
        self.assertIsNot(self.gt.edge_allowed, self.t.edge_allowed)
        with self.assertRaises(TypeError):
            self.gt.edge_allowed[0] = False
        self.t.edge_allowed[0] = False
        self.assertEqual(self.gt.edge_allowed, (True, True))

    def test_hidden_field_denied(self):
        for f in ("output_tokens", "cloud_net", "_ctx"):
            with self.assertRaises(PermissionError):
                getattr(self.gt, f)
        with self.assertRaises(AttributeError):
            self.gt.deadline = 1.0  # FrozenInstanceError is subclass of AttributeError
        with self.assertRaises(PermissionError):
            self.ge[0].busy_count()


class TestIdentityBinding(unittest.TestCase):
    def test_policy_identity_binding(self):
        sm = RunStateModel(seed=1)
        t = _task()
        pols = make_policies_v103f(seed=1, scenario="E4", state_model=sm)
        # static_rule tagged Static；冒充 Greedy 必须失败
        with self.assertRaises(ValueError):
            run_policy_v103f([t], pols["static_rule"], scenario="E4", state_model=sm,
                             policy_name="Greedy")
        # 正确身份可运行
        _, _, ev = run_policy_v103f([t], pols["static_rule"], scenario="E4",
                                    state_model=sm, policy_name="Static")
        self.assertEqual(len(ev), 1)
        # B3 不能冒充 Static
        b3 = make_b3_policies_v103f(seed=1, scenario="E4", state_model=sm)["B3-2"]
        with self.assertRaises(ValueError):
            run_policy_v103f([t], b3, scenario="E4", state_model=sm, policy_name="Static")

    def test_unknown_policy_rejected(self):
        sm = RunStateModel(seed=1)
        t = _task()
        with self.assertRaises(ValueError):
            run_policy_v103f([t], lambda a, b, c: "edge1", scenario="E4",
                             state_model=sm, policy_name="Hacker")

    def test_ppo_dqn_raw_call_rejected(self):
        sm = RunStateModel(seed=1)
        t = _task()
        edges = [_Pool(1, "edge1"), _Pool(2, "edge2")]
        cloud = _Pool(4, "cloud")
        meta = {"obs_version": OBS_VERSION_V103F, "obs_schema_hash": OBS_SCHEMA_HASH}
        class Dummy:
            obs_meta = meta
            def predict(self, obs, action_masks=None, deterministic=True):
                return int(np.flatnonzero(action_masks)[0]), None
        ppo = make_ppo_policy_v103f(Dummy(), scenario="E4", state_model=sm)
        with self.assertRaises(TypeError):
            ppo(t, edges, cloud)
        class FakeQ:
            device = "cpu"
            def q_net(self, x):
                raise AssertionError("should not be called on raw input")
        dqn = make_dqn_policy_v103f(FakeQ(), scenario="E4", state_model=sm)
        with self.assertRaises(TypeError):
            dqn(t, edges, cloud)

    def test_reflection_escape_raises_in_runner(self):
        sm = RunStateModel(seed=1)
        t = _task()
        for fn in (
            lambda t, e, c: vars(t),
            lambda t, e, c: t.__dict__,
            lambda t, e, c: object.__getattribute__(t, "_task"),
            lambda t, e, c: t.output_tokens,
        ):
            # 显式登记为 Greedy 后再逃逸，确保被信息接口而非注册表提前挡下
            register_test_policy("Greedy", fn)
            with self.assertRaises((PermissionError, TypeError, AttributeError)):
                run_policy_v103f([t], fn, scenario="E4", state_model=sm,
                                 policy_name="Greedy")


if __name__ == "__main__":
    unittest.main()
