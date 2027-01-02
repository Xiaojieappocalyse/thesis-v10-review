# -*- coding: utf-8 -*-
"""Day 4-B B4 负向测试：完整 pre/post 物理状态审计与 E4/E4-neutral 干预边界。"""
import copy
from dataclasses import replace
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator import Task
from load_state_model import RunStateModel
from scenario_runner_v103f import (
    _canonical_json_sha256, assert_intervention_boundary, assert_pair_contract,
    intervention_audit, make_paired_e4_neutral, pair_audit, run_policy_v103f)
from policies_v103f import make_policies_v103f


def _tasks():
    return [
        Task(tid=0, type_key="alarm", arrival=0.0, data_bytes=10000,
             input_tokens=300, output_tokens=60, deadline=5.0, level="L1",
             local_rule_ok=True, cloud_allowed=False, edge_allowed=[True, True],
             output_est=60.0, zone="production"),
        Task(tid=1, type_key="qa", arrival=1.0, data_bytes=12000,
             input_tokens=400, output_tokens=80, deadline=8.0, level="L2",
             local_rule_ok=True, cloud_allowed=True, edge_allowed=[True, True],
             output_est=80.0, zone="management"),
    ]


def _paired(seed=42):
    sm = RunStateModel(seed=seed)
    e4, neu, audit0 = make_paired_e4_neutral(seed=seed, load_mult=0.5,
                                             state_model=sm, tasks=_tasks())
    return e4, neu, sm, audit0


class TestCompletePhysicalSnapshot(unittest.TestCase):
    def test_pre_post_hash_covers_all_key_physical_state(self):
        e4, neu, sm, _ = _paired()
        audit = intervention_audit(e4, neu, sm)
        self.assertTrue(assert_intervention_boundary(audit))
        snap = audit["pre_state_snapshot"]
        for key in ("seed0", "task_index", "tasks_physical_sha256",
                    "state_model_sha256", "edge_avail", "cloud_avail",
                    "chains_triples", "events_heap", "rng_state", "obs_1_25"):
            self.assertIn(key, snap, f"pre_state_snapshot missing {key}")
        for key in ("pre_state_hash", "post_state_hash", "pre_state_equal",
                    "post_state_equal"):
            self.assertIn(key, audit)
        self.assertEqual(audit["pre_state_hash"],
                         _canonical_json_sha256(snap))
        self.assertNotEqual(audit["pre_state_hash"], audit["post_state_hash"])

        # 逐字段故意篡改物理快照：哈希必须变化，边界断言必须失败
        mutations = {
            "task_index": lambda d: d.__setitem__("task_index", d["task_index"] + 1),
            "tasks_physical_sha256": lambda d: d.__setitem__("tasks_physical_sha256", "tampered"),
            "state_model_sha256": lambda d: d.__setitem__("state_model_sha256", "tampered"),
            "edge_avail": lambda d: d["edge_avail"][0].__setitem__(0, 999.0),
            "cloud_avail": lambda d: d["cloud_avail"].__setitem__(0, 999.0),
            "chains_triples": lambda d: d["chains_triples"]["edge1"][0].append((1.0, 1.0, 2.0)),
            "events_heap": lambda d: d["events_heap"].append([1.0, "edge1", 0]),
            "obs_1_25": lambda d: d["obs_1_25"].__setitem__(0, -999.0),
        }
        for name, mutate in mutations.items():
            with self.subTest(mutation=name):
                bad = copy.deepcopy(audit)
                mutate(bad["pre_state_snapshot"])
                bad["pre_state_hash"] = _canonical_json_sha256(bad["pre_state_snapshot"])
                bad["pre_state_equal"] = False
                with self.assertRaises(AssertionError):
                    assert_intervention_boundary(bad)
                self.assertNotEqual(bad["pre_state_hash"], audit["pre_state_hash"])

    def test_event_environment_state_hash_is_real_physical_hash(self):
        e4, neu, _sm, _ = _paired()
        pols_e4 = make_policies_v103f(seed=1, scenario="E4", state_model=e4.state_model)
        pols_neu = make_policies_v103f(seed=1, scenario="E4-neutral", state_model=neu.state_model)
        _, _, ev4 = run_policy_v103f(_tasks(), pols_e4["greedy_ept"], scenario="E4",
                                     state_model=e4.state_model, policy_name="Greedy")
        _, _, evn = run_policy_v103f(_tasks(), pols_neu["greedy_ept"], scenario="E4-neutral",
                                     state_model=neu.state_model, policy_name="Greedy")
        self.assertEqual(ev4[0]["environment_state_hash"], evn[0]["environment_state_hash"])
        self.assertEqual(len(ev4[0]["environment_state_hash"]), 64)
        # 篡改一臂任务的隐藏物理字段 cloud_net → 事件环境哈希必须变化
        mutated = _tasks()
        mutated[0].cloud_net = 12.345
        _, _, ev_bad = run_policy_v103f(mutated, pols_e4["greedy_ept"], scenario="E4",
                                        state_model=e4.state_model, policy_name="Greedy")
        self.assertNotEqual(ev4[0]["environment_state_hash"],
                            ev_bad[0]["environment_state_hash"])


class TestInterventionBoundaryNegative(unittest.TestCase):
    def test_tamper_task_physical_attributes(self):
        for attr, value in (("deadline", 99.0), ("output_tokens", 999),
                            ("tf1", 0.777), ("cloud_net", 11.0)):
            with self.subTest(attr=attr):
                e4, neu, sm, _ = _paired()
                setattr(neu.tasks[0], attr, value)
                with self.assertRaises(AssertionError):
                    assert_intervention_boundary(intervention_audit(e4, neu, sm))

    def test_tamper_state_timeline(self):
        e4, neu, sm, _ = _paired()
        s0 = neu.state_model._snaps[0]
        neu.state_model._snaps[0] = replace(s0, load_index=s0.load_index + 0.3)
        with self.assertRaises(AssertionError):
            assert_intervention_boundary(intervention_audit(e4, neu, sm))
        e4, neu, sm, _ = _paired()
        s0 = neu.state_model._snaps[0]
        neu.state_model._snaps[0] = replace(s0, fault_state=1)
        with self.assertRaises(AssertionError):
            assert_intervention_boundary(intervention_audit(e4, neu, sm))

    def test_tamper_initial_physical_state(self):
        for target in ("edge_avail", "cloud_avail", "chains", "events", "index"):
            with self.subTest(target=target):
                e4, neu, sm, _ = _paired()
                if target == "edge_avail":
                    neu.edge_avail[0][0] += 3.5
                elif target == "cloud_avail":
                    neu.cloud_avail[0] += 3.5
                elif target == "chains":
                    neu.chains["edge1"][0].add(0.0, 0.0, 1.0)
                elif target == "events":
                    import heapq
                    heapq.heappush(neu._events, (1.0, "edge1", 0))
                elif target == "index":
                    neu.i = 1
                # 篡改发生在已 reset 的 env 上：不经 reset 的 pair_audit 必须检出
                a = pair_audit(e4, neu, sm)
                self.assertNotEqual(a["initial_e4"], a["initial_neu"])
                with self.assertRaises(AssertionError):
                    assert_pair_contract(e4, neu, a)
                # 同一篡改注入 pre_state_snapshot 后，干预边界断言也必须检出
                base_e4, base_neu, base_sm, _ = _paired()
                bad = intervention_audit(base_e4, base_neu, base_sm)
                bad["pre_state_snapshot"] = a["initial_neu"]
                bad["pre_state_hash"] = _canonical_json_sha256(bad["pre_state_snapshot"])
                with self.assertRaises(AssertionError):
                    assert_intervention_boundary(bad)

    def test_tamper_physical_mask_outside_business_bits(self):
        e4, neu, sm, _ = _paired()
        # local_rule_ok 是物理约束，不是业务约束；篡改后 physical_mask 必不同
        neu.tasks[0].local_rule_ok = False
        a = intervention_audit(e4, neu, sm)
        self.assertFalse(a["physical_mask_equal"])
        with self.assertRaises(AssertionError):
            assert_intervention_boundary(a)

    def test_tamper_business_mask_is_visible_but_not_physical(self):
        """业务位允许不同，但物理快照与 pre/post 哈希仍须一致。"""
        e4, neu, sm, _ = _paired()
        a = intervention_audit(e4, neu, sm)
        self.assertTrue(assert_intervention_boundary(a))
        self.assertEqual(a["obs_dim26_e4_neu"], (0.0, 1.0))
        self.assertTrue(a["pre_state_equal"])
        self.assertTrue(a["post_state_equal"])

    def test_event_level_pre_post_hash_covers_state_model_and_detects_tamper(self):
        """P0-2：事件级 pre/post 完整物理快照含外生状态模型，路径审计逐事件检出篡改。"""
        from scenario_runner_v103f import policy_path_audit
        sm = RunStateModel(seed=1)
        tasks = _tasks()
        pols_e4 = make_policies_v103f(seed=1, scenario="E4", state_model=sm)
        pols_neu = make_policies_v103f(seed=1, scenario="E4-neutral", state_model=sm)
        _, _, ev4 = run_policy_v103f(tasks, pols_e4["greedy_ept"], scenario="E4",
                                     state_model=sm, policy_name="Greedy")
        for ev in ev4:
            self.assertEqual(ev["environment_state_hash"], ev["pre_state_hash"])
            self.assertEqual(len(ev["pre_state_hash"]), 64)
            self.assertEqual(len(ev["post_state_hash"]), 64)
            for snap in (ev["pre_state_snapshot"], ev["post_state_snapshot"]):
                self.assertIn("state_model_sha256", snap)
                self.assertIn("state_model_current", snap)
                self.assertIn("task_physical_sha256", snap)
        summary = policy_path_audit(tasks, {"Greedy": pols_e4["greedy_ept"]},
                                    {"Greedy": pols_neu["greedy_ept"]}, sm)
        self.assertTrue(summary["Greedy"]["pre_post_hash_prefix_equal"])
        self.assertGreater(summary["Greedy"]["hash_checked_events"], 0)
        # 篡改一臂外生状态模型时间线 → 首次业务干预前物理哈希必不一致
        sm_neu = RunStateModel(seed=1)
        s0 = sm_neu._snaps[0]
        sm_neu._snaps[0] = replace(s0, load_index=s0.load_index + 0.3)
        with self.assertRaises(AssertionError):
            policy_path_audit(tasks, {"Greedy": pols_e4["greedy_ept"]},
                              {"Greedy": pols_neu["greedy_ept"]}, sm,
                              state_model_neu=sm_neu)


if __name__ == "__main__":
    unittest.main()
