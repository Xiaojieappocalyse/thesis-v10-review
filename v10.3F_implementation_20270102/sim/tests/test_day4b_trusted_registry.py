# -*- coding: utf-8 -*-
"""Day 4-B 独立对抗性核验整改：可信策略注册表、身份绑定与快照间接引用测试。"""
import gc
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator import Task
from env import _Pool, _PoolView
from load_state_model import RunStateModel
import policy_context
from policy_context import (POLICY_CONTEXT_ALIASES, TRUSTED_POLICIES,
                            GuardedPool, GuardedTask, _tag_trusted_impl,
                            guard_decision)
from policies_v103f import make_b3_policies_v103f, make_policies_v103f
from eval_v103f import make_ppo_policy_v103f
from obs_v103f import OBS_VERSION_V103F, OBS_SCHEMA_HASH
from scenario_runner_v103f import run_policy_v103f


def _task():
    return Task(tid=0, type_key="alarm", arrival=0.0, data_bytes=10000,
                input_tokens=300, output_tokens=60, deadline=5.0, level="L1",
                local_rule_ok=True, cloud_allowed=False, edge_allowed=[True, True],
                output_est=60.0)


class TestTrustedPolicyRegistry(unittest.TestCase):
    def setUp(self):
        self.sm = RunStateModel(seed=1)
        self.task = _task()
        self.pols = make_policies_v103f(seed=1, scenario="E4", state_model=self.sm)

    def test_spoofed_callable_with_forged_tag_rejected(self):
        """自定义 callable 即使伪造 policy_context_name，未登记仍必须被拒绝。"""
        spoof = lambda t, e, c: "edge1"
        spoof.policy_context_name = "Greedy"
        with self.assertRaises(ValueError):
            run_policy_v103f([self.task], spoof, scenario="E4",
                             state_model=self.sm, policy_name="Greedy")

    def test_registered_policy_object_replacement_rejected(self):
        """注册后替换字典中的策略对象，不得借原身份执行。"""
        registered = self.pols["greedy_ept"]
        _, _, ev = run_policy_v103f([self.task], registered, scenario="E4",
                                    state_model=self.sm, policy_name="Greedy")
        self.assertEqual(len(ev), 1)
        # 将工厂返回的策略字典项替换为未登记对象，不得借 Greedy 身份执行
        replacement = lambda t, e, c: "cloud"
        self.pols["greedy_ept"] = replacement
        with self.assertRaises(ValueError):
            run_policy_v103f([self.task], self.pols["greedy_ept"], scenario="E4",
                             state_model=self.sm, policy_name="Greedy")

    def test_registered_policy_tag_tampering_rejected(self):
        """注册后修改 callable 标签或 B3 实例标签，必须被拒绝。"""
        fn = self.pols["greedy_ept"]
        orig = fn.policy_context_name
        try:
            fn.policy_context_name = "Static"
            with self.assertRaises(ValueError):
                run_policy_v103f([self.task], fn, scenario="E4",
                                 state_model=self.sm, policy_name="Greedy")
        finally:
            fn.policy_context_name = orig

        b3 = make_b3_policies_v103f(seed=1, scenario="E4", state_model=self.sm)["B3-2"]
        with self.assertRaises(ValueError):
            run_policy_v103f([self.task], b3, scenario="E4",
                             state_model=self.sm, policy_name="Static")
        try:
            b3.policy_context_name = "Static"
            with self.assertRaises(ValueError):
                run_policy_v103f([self.task], b3, scenario="E4",
                                 state_model=self.sm, policy_name="B3-2")
            with self.assertRaises(ValueError):
                run_policy_v103f([self.task], b3, scenario="E4",
                                 state_model=self.sm, policy_name="Static")
        finally:
            b3.policy_context_name = "B3"

    def test_direct_registry_write_and_alias_mutation_denied(self):
        """无私有 token 的写入与身份别名表改写必须失败。"""
        rogue = lambda t, e, c: "edge1"
        rogue.policy_context_name = "Greedy"
        with self.assertRaises(PermissionError):
            TRUSTED_POLICIES.register("Greedy", rogue, source="factory", token=None)
        with self.assertRaises(TypeError):
            POLICY_CONTEXT_ALIASES["Hacker"] = "Hacker"

    def test_frozen_registry_rejects_new_or_replaced_implementations(self):
        """冻结后禁止新增或替换已登记实现；恢复现场避免污染其他测试。"""
        from test_policy_fixture import make_fixture_policy
        before = TRUSTED_POLICIES.is_frozen()
        try:
            TRUSTED_POLICIES.freeze()
            with self.assertRaises(PermissionError):
                make_fixture_policy("PPO", "force_edge2")
            with self.assertRaises(PermissionError):
                _tag_trusted_impl("Greedy", self.pols["greedy_ept"], source="factory")
        finally:
            TRUSTED_POLICIES._frozen = before

    def test_public_registration_api_removed_and_runtime_lambda_rejected(self):
        """P0-1：不存在替调用方自动提供 token 的公开注册入口；运行期 lambda 无法登记。"""
        self.assertFalse(hasattr(policy_context, "register_factory_policy"))
        self.assertFalse(hasattr(policy_context, "register_test_policy"))
        rogue = lambda t, e, c: "edge1"
        rogue.policy_context_name = "Greedy"
        with self.assertRaises(PermissionError):
            _tag_trusted_impl("Greedy", rogue, source="factory")
        with self.assertRaises(ValueError):
            run_policy_v103f([self.task], rogue, scenario="E4",
                             state_model=self.sm, policy_name="Greedy")
        import inspect
        from scenario_runner_v103f import run_policy_by_id
        params = inspect.signature(run_policy_by_id).parameters
        self.assertNotIn("choose_layer", params)
        self.assertNotIn("impl", params)

    def test_factory_registered_ppo_and_b3_identities(self):
        """工厂登记的 PPO/B3 实现也应通过注册表身份校验。"""
        class Dummy:
            obs_meta = {"obs_version": OBS_VERSION_V103F,
                        "obs_schema_hash": OBS_SCHEMA_HASH}
            def predict(self, obs, action_masks=None, deterministic=True):
                return int(__import__("numpy").flatnonzero(action_masks)[0]), None
        ppo = make_ppo_policy_v103f(Dummy(), scenario="E4", state_model=self.sm)
        _, _, ev = run_policy_v103f([self.task], ppo, scenario="E4",
                                    state_model=self.sm, policy_name="PPO")
        self.assertEqual(len(ev), 1)
        b3 = make_b3_policies_v103f(seed=1, scenario="E4", state_model=self.sm)["B3-2"]
        _, _, ev_b3 = run_policy_v103f([self.task], b3, scenario="E4",
                                       state_model=self.sm, policy_name="B3-2")
        self.assertEqual(len(ev_b3), 1)


class TestSnapshotNoIndirectMutableRef(unittest.TestCase):
    def test_no_raw_objects_in_referent_graph(self):
        """快照的对象引用图中不得出现原始 Task/_Pool/_PoolView。"""
        t = _task()
        edges = [_Pool(1, "edge1"), _Pool(2, "edge2")]
        cloud = _Pool(4, "cloud")
        views = [_PoolView(p, p.feat(0.0), 0.0) for p in edges + [cloud]]
        gt, ge, gc = guard_decision("Greedy", t, views[:2], views[2], now=0.0)

        def refs(obj):
            """枚举 frozen+slots 快照的全部字段值及其直接引用，检查原始可变对象。"""
            found = []
            for slot in type(obj).__slots__:
                val = object.__getattribute__(obj, slot)
                found.append(val)
                if isinstance(val, tuple):
                    found.extend(val)
            return [r for r in found
                    if isinstance(r, (Task, _Pool, _PoolView, list, dict, set))]

        self.assertEqual(refs(gt), [])
        for snap in list(ge) + [gc]:
            self.assertIsInstance(snap, GuardedPool)
            self.assertEqual(refs(snap), [])
        self.assertIsInstance(gt, GuardedTask)
        self.assertIsInstance(gt.edge_allowed, tuple)
        self.assertEqual(len(gt.__slots__), len(TASK_FIELDS_SLOTS))
        for s in GuardedPool.__slots__:
            self.assertIsInstance(object.__getattribute__(gc, s), (int, float, str))

    def test_mutation_of_source_does_not_affect_snapshot(self):
        t = _task()
        edges = [_Pool(1, "edge1"), _Pool(2, "edge2")]
        cloud = _Pool(4, "cloud")
        gt, ge, gc = guard_decision("Greedy", t, edges, cloud, now=0.0)
        before = (gt.deadline, gt.edge_allowed, gc.busy_frac, gc.load_est)
        t.deadline = 999.0
        t.edge_allowed[0] = False
        cloud.offer(t, 0.0, "fifo")
        after = (gt.deadline, gt.edge_allowed, gc.busy_frac, gc.load_est)
        self.assertEqual(before, after)


TASK_FIELDS_SLOTS = (
    "tid", "type_key", "arrival", "data_bytes", "input_tokens",
    "output_est", "deadline", "level", "local_rule_ok",
    "tf1", "tf2", "zone", "cloud_allowed", "edge_allowed",
)


if __name__ == "__main__":
    unittest.main()
