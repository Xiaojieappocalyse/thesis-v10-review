# -*- coding: utf-8 -*-
"""Day4B P0-2 follow-up：策略调用前/后与动作执行后三阶段状态边界的两项针对性测试。"""
from unittest.mock import patch
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator import Task
from load_state_model import RunStateModel
from policies_v103f import make_policies_v103f
from scenario_runner_v103f import (
    _canonical_json_sha256, policy_path_audit, runner_physical_state_snapshot,
    run_policy_v103f, state_hash)
from test_policy_fixture import make_state_mutating_fixture


def _tasks():
    return [
        Task(tid=0, type_key="qa", arrival=0.0, data_bytes=12000,
             input_tokens=400, output_tokens=80, deadline=8.0, level="L2",
             local_rule_ok=True, cloud_allowed=True, edge_allowed=[True, True],
             output_est=80.0, zone="management"),
        Task(tid=1, type_key="alarm", arrival=1.0, data_bytes=10000,
             input_tokens=300, output_tokens=60, deadline=5.0, level="L1",
             local_rule_ok=True, cloud_allowed=False, edge_allowed=[True, True],
             output_est=60.0, zone="production"),
        Task(tid=2, type_key="alarm", arrival=2.0, data_bytes=10000,
             input_tokens=300, output_tokens=60, deadline=5.0, level="L1",
             local_rule_ok=True, cloud_allowed=False, edge_allowed=[True, True],
             output_est=60.0, zone="production"),
    ]


class TestPolicyCallStateBoundary(unittest.TestCase):
    def test_mutating_state_model_during_policy_call_is_blocked_before_action(self):
        """A：策略 callable 篡改 state_model 时间线/当前状态 → 阻断动作、不记录事件。"""
        from env import _Pool

        for mode in ("timeline", "current"):
            with self.subTest(mode=mode):
                sm = RunStateModel(seed=1)
                attack = make_state_mutating_fixture("Greedy", sm, mode=mode)
                before_hash = state_hash(sm)
                with patch("scenario_runner_v103f._event_record") as rec_mock, \
                     patch.object(_Pool, "offer") as offer_mock:
                    with self.assertRaises(AssertionError) as ctx:
                        run_policy_v103f(_tasks()[:1], attack, scenario="E4",
                                         state_model=sm, policy_name="Greedy",
                                         collect_events=True)
                msg = str(ctx.exception)
                self.assertIn("policy mutated physical environment", msg)
                self.assertIn("policy='Greedy'", msg)
                self.assertIn("task_id=0", msg)
                self.assertIn("stage=policy_call", msg)
                self.assertEqual(rec_mock.call_count, 0, "不得记录正常完成事件")
                self.assertEqual(offer_mock.call_count, 0, "不得执行任务动作")
                self.assertNotEqual(state_hash(sm), before_hash, "攻击须真实修改状态模型")

    def test_normal_greedy_three_stage_boundaries_and_hash_consistency(self):
        """B：正常策略三阶段状态采样顺序、快照 detached 性与路径审计结果。"""
        sm = RunStateModel(seed=1)
        tasks = _tasks()
        pols_e4 = make_policies_v103f(seed=1, scenario="E4", state_model=sm)
        pols_neu = make_policies_v103f(seed=1, scenario="E4-neutral", state_model=sm)

        real_snap = runner_physical_state_snapshot
        calls = []

        def spy(*args, **kwargs):
            snap = real_snap(*args, **kwargs)
            calls.append(snap)
            return snap

        with patch("scenario_runner_v103f.runner_physical_state_snapshot", side_effect=spy):
            _, _, events = run_policy_v103f(
                tasks, pols_e4["greedy_ept"], scenario="E4", state_model=sm,
                policy_name="Greedy", collect_events=True)

        self.assertEqual(len(events), len(tasks))
        self.assertEqual(len(calls), 3 * len(events), "每事件须采集 pre/post-policy/post-action 三次")

        def assert_pure_json(obj):
            self.assertIsInstance(obj, (dict, list, str, int, float, bool, type(None)))
            if isinstance(obj, dict):
                for k, v in obj.items():
                    self.assertIsInstance(k, str)
                    assert_pure_json(v)
            elif isinstance(obj, list):
                for v in obj:
                    assert_pure_json(v)

        for i, ev in enumerate(events):
            pre, post_policy, post_action = calls[3 * i:3 * i + 3]
            self.assertEqual(ev["pre_state_snapshot"], pre)
            self.assertEqual(ev["pre_state_hash"], _canonical_json_sha256(pre))
            self.assertEqual(ev["post_policy_state_snapshot"], post_policy)
            self.assertEqual(ev["post_policy_state_hash"], _canonical_json_sha256(post_policy))
            self.assertEqual(ev["post_state_snapshot"], post_action)
            self.assertEqual(ev["post_state_hash"], _canonical_json_sha256(post_action))
            self.assertEqual(ev["environment_state_hash"], ev["pre_state_hash"])
            self.assertEqual(ev["pre_state_hash"], ev["post_policy_state_hash"])
            self.assertEqual(ev["pre_state_snapshot"], ev["post_policy_state_snapshot"])
            for snap in (ev["pre_state_snapshot"], ev["post_policy_state_snapshot"],
                         ev["post_state_snapshot"]):
                assert_pure_json(snap)
                self.assertIn("state_model_sha256", snap)
                self.assertIn("state_model_current", snap)
            # 不强制 post_state_hash != pre_state_hash：某些动作可能不改变哈希字段

        summary = policy_path_audit(
            tasks, {"Greedy": pols_e4["greedy_ept"]},
            {"Greedy": pols_neu["greedy_ept"]}, sm)
        self.assertTrue(summary["Greedy"]["physical_mask_xor_zero"])
        self.assertTrue(summary["Greedy"]["policy_purity_ok"])
        self.assertTrue(summary["Greedy"]["post_action_hash_ok"])
        self.assertTrue(summary["Greedy"]["pre_post_hash_prefix_equal"])
        self.assertGreater(summary["Greedy"]["prefix_events_checked"], 0)


if __name__ == "__main__":
    unittest.main()
