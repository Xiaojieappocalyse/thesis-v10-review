# -*- coding: utf-8 -*-
"""Day 4 P0 验收测试：PolicyContext 强制、keyed RNG、intervention audit、MaskedDQN 边界、manifest、schema。"""
import os
import sys
import unittest

import numpy as np
import torch as th
import gymnasium as gym

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator import Task
from load_state_model import RunStateModel
from obs_v103f import (OBS_DIM_V103F, OBS_VERSION_V103F, OBS_SCHEMA_PATH,
                       OBS_SCHEMA_HASH, load_obs_schema, build_obs_vector_v103f)
from obs_view import PoolFeat
from business_mask import physical_mask
from policy_context import (PolicyContext, guard_decision,
                            check_same_information_set, register_test_policy)
from rng_keyed import keyed_uniform, keyed_random
from policies_v103f import B3Policy, make_policies_v103f, make_b3_policies_v103f
from scenario_runner_v103f import (make_paired_e4_neutral, intervention_audit,
                                   assert_intervention_boundary, run_policy_v103f,
                                   policy_path_audit)
from masked_dqn import masked_target_max, MaskedReplayBuffer, MaskedDQN
from eval_v103f import make_ppo_policy_v103f, make_dqn_policy_v103f
from experiment_manifest import (build_experiment_manifest, manifest_hash,
                                 verify_manifest, sha256_file)
from gym_env_v103f import EdgeOffloadEnvV103F
from env import _Pool


def _task(tid=0, arrival=0.0, local=True, cloud=False, edge=(True, True), type_key="alarm"):
    return Task(tid=tid, type_key=type_key, arrival=arrival, data_bytes=10000,
                input_tokens=300, output_tokens=60, deadline=5.0,
                level="L1" if type_key != "qa" else "L2",
                local_rule_ok=local, cloud_allowed=cloud, edge_allowed=edge,
                output_est=60.0)


class TestPolicyContextEnforce(unittest.TestCase):
    def test_guard_hides_fields(self):
        t = _task()
        edges = [_Pool(1, "edge1"), _Pool(2, "edge2")]
        cloud = _Pool(4, "cloud")
        gt, ge, gc = guard_decision("Greedy", t, edges, cloud)
        self.assertEqual(gt.tid, 0)
        with self.assertRaises(PermissionError):
            _ = gt.output_tokens
        with self.assertRaises(PermissionError):
            _ = gt.cloud_net
        with self.assertRaises(PermissionError):
            ge[0].busy_count()
        with self.assertRaises(AttributeError):
            gt.deadline = 1.0

    def test_runner_enforces_context(self):
        sm = RunStateModel(seed=1)
        tasks = [_task(0, local=True, cloud=False)]
        leaky = lambda t, e, c: "edge1" if t.output_tokens > 0 else "edge2"
        ok = lambda t, e, c: "edge1"
        register_test_policy("Greedy", leaky)
        register_test_policy("Greedy", ok)
        with self.assertRaises(PermissionError):
            run_policy_v103f(tasks, leaky, scenario="E4", state_model=sm)
        # 正常策略（通过 guard）仍可运行
        recs, util, events = run_policy_v103f(
            tasks, ok, scenario="E4", state_model=sm)
        self.assertEqual(len(recs), 1)
        self.assertEqual(len(events), 1)


class TestKeyedRNG(unittest.TestCase):
    def test_order_independent(self):
        u1 = keyed_uniform(7, "b3_epsilon", 11, 0)
        u2 = keyed_uniform(7, "b3_epsilon", 11, 0)
        self.assertEqual(u1, u2)
        # 调换调用顺序不改变结果
        _ = [keyed_uniform(7, "b3_epsilon", tid, 0) for tid in (3, 2, 1)]
        self.assertEqual(keyed_uniform(7, "b3_epsilon", 11, 0), u1)
        self.assertNotEqual(keyed_uniform(7, "b3_epsilon", 11, 0),
                            keyed_uniform(7, "b3_epsilon", 12, 0))
        self.assertNotEqual(keyed_uniform(7, "b3_epsilon", 11, 0),
                            keyed_uniform(7, "b3_epsilon", 11, 1))

    def test_cross_arm_and_event_namespace(self):
        u = keyed_uniform(7, "b3_epsilon", 42, 0)
        self.assertEqual(keyed_uniform(7, "b3_epsilon", 42, 0), u)
        # 其他 event_type 使用不同命名空间，不影响已有事件
        _ = keyed_uniform(7, "ppl_exploration", 42, 0)
        self.assertEqual(keyed_uniform(7, "b3_epsilon", 42, 0), u)
        self.assertNotEqual(keyed_uniform(7, "b3_epsilon", 42, 0),
                            keyed_uniform(7, "b3_epsilon_other", 42, 0))

    def test_b3_uses_keyed_rng_not_stateful(self):
        sm = RunStateModel(seed=1)
        edges = [_Pool(1, "edge1"), _Pool(2, "edge2")]
        cloud = _Pool(4, "cloud")
        base = make_policies_v103f(seed=7, scenario="E4", state_model=sm)["greedy_ept"]
        b = B3Policy(2, "E4", sm, base, seed=7)
        self.assertFalse(hasattr(b, "rng"))
        # 同一 task 重复调用不因 RNG 状态推进而改变（经 guard）
        t = _task(0, local=True, cloud=True)
        gt, ge, gc = guard_decision("Greedy", t, edges, cloud)
        outs = [b(gt, ge, gc) for _ in range(3)]
        self.assertEqual(len(set(outs)), 1)


class TestInterventionAudit(unittest.TestCase):
    def test_intervention_boundary(self):
        sm = RunStateModel(seed=42)
        tasks = [_task(0, local=True, cloud=False), _task(1, local=True, cloud=True, type_key="qa")]
        e4, neu, audit0 = make_paired_e4_neutral(seed=42, load_mult=0.5, state_model=sm, tasks=tasks)
        audit = intervention_audit(e4, neu, sm)
        self.assertTrue(audit["physical_mask_equal"])
        self.assertTrue(audit["mask_formula_match"])
        self.assertTrue(audit["mask_diff_only_business"])
        self.assertTrue(audit["probe_reward_equal"])
        self.assertTrue(audit["probe_executed_equal"])
        self.assertTrue(audit["probe_next_obs_1_25_equal"])
        self.assertTrue(assert_intervention_boundary(audit))
        # 篡改任务属性后 must fail
        neu.tasks[0].deadline += 1.0
        a2 = intervention_audit(e4, neu, sm)
        with self.assertRaises(AssertionError):
            assert_intervention_boundary(a2)


class TestMaskedDQNBoundaries(unittest.TestCase):
    def test_terminal_vs_nonterminal_all_false(self):
        q = th.tensor([[10., 9., 8., 100.], [1., 2., 3., 4.]])
        m = th.tensor([[1, 1, 1, 0], [0, 0, 0, 0]])
        out = masked_target_max(q, m, dones=[0.0, 1.0]).tolist()
        self.assertEqual(out[0], 10.0)
        self.assertEqual(out[1], 0.0)
        with self.assertRaises(ValueError):
            masked_target_max(q, m, dones=[0.0, 0.0])

    def test_replay_mask_alignment(self):
        buf = MaskedReplayBuffer(
            8, gym.spaces.Box(low=-10, high=10, shape=(2,), dtype=np.float32),
            gym.spaces.Discrete(4), device="cpu", n_envs=1)
        for i in range(6):
            obs = np.array([[float(i), 0.0]], dtype=np.float32)
            next_obs = np.array([[float(i + 1), 0.0]], dtype=np.float32)
            mask = [[1.0, 1.0, 0.0, 0.0]] if i % 2 == 0 else [[1.0, 0.0, 0.0, 1.0]]
            buf.add(obs, next_obs, np.array([[0]], dtype=np.int64),
                    np.array([1.0], dtype=np.float32), np.array([0.0], dtype=np.float32),
                    [{"next_action_mask": mask[0], "TimeLimit.truncated": False}])
        self.assertEqual(int(buf.pos), 6)
        for i in range(6):
            expected = [1.0, 1.0, 0.0, 0.0] if i % 2 == 0 else [1.0, 0.0, 0.0, 1.0]
            self.assertEqual(buf.next_action_masks[i, 0].tolist(), expected)


class TestManifestAndSchema(unittest.TestCase):
    def test_manifest_and_hash(self):
        m = build_experiment_manifest("E4", (1, 2), load_mult=1.0, burst_mult=1.0)
        for k in ("code_commit", "obs_schema_hash", "checkpoint_hash",
                  "scenario_config_hash", "seed_manifest", "policy_version",
                  "reward_version", "rng_version"):
            self.assertIn(k, m)
        self.assertEqual(m["obs_schema_hash"], OBS_SCHEMA_HASH)
        self.assertTrue(verify_manifest(m))
        h1 = manifest_hash(m)
        m2 = build_experiment_manifest("E4", (1, 2), load_mult=1.0, burst_mult=1.0)
        self.assertEqual(h1, manifest_hash(m2))
        m3 = build_experiment_manifest("E4", (1, 3), load_mult=1.0, burst_mult=1.0)
        self.assertNotEqual(m["scenario_config_hash"], m3["scenario_config_hash"])
        # checkpoint hash 用 schema 文件做示例，verify 可核
        m4 = build_experiment_manifest("E4", (1,), checkpoint_path=OBS_SCHEMA_PATH)
        self.assertEqual(m4["checkpoint_hash"], sha256_file(OBS_SCHEMA_PATH))
        self.assertTrue(verify_manifest(m4, checkpoint_path=OBS_SCHEMA_PATH))

    def test_schema_and_observation_semantics(self):
        schema = load_obs_schema()
        self.assertEqual(len(schema["dims"]), OBS_DIM_V103F)
        for d in schema["dims"]:
            for k in ("dim", "name", "dtype", "unit", "valid_range", "norm",
                      "source", "visible_by_strategy", "missing_policy", "future_info"):
                self.assertIn(k, d)
            self.assertFalse(d["future_info"])
        # 逐维范围/NaN 检查（构造样本）
        t = _task(0, local=True, cloud=False)
        feats = {"edge1": PoolFeat(0.5, 2, 3), "edge2": PoolFeat(1.0, 0, 0),
                 "cloud": PoolFeat(0.25, 4, 1)}
        sm = RunStateModel(seed=42)
        o = build_obs_vector_v103f(t, feats, state=sm.at(0.0), progress=0.5, scenario="E4")
        self.assertEqual(o.shape, (26,))
        self.assertTrue(np.isfinite(o).all())
        self.assertAlmostEqual(float(o[21:24].sum()), 1.0)
        for i in range(26):
            lo, hi = schema["dims"][i]["valid_range"]
            # tf/progress/pending 等范围均是 [0,1] 或 [0,3]; obs 值应落在 schema 范围
            self.assertGreaterEqual(float(o[i]), lo - 1e-6, f"dim {i+1} below range")
            self.assertLessEqual(float(o[i]), hi + 1e-6, f"dim {i+1} above range")


class TestPPOFalseEndToEnd(unittest.TestCase):
    def test_runner_none_no_legal_unserved(self):
        sm = RunStateModel(seed=1)
        tasks = [_task(0, local=False, cloud=False, edge=(False, False)),
                 _task(1, local=True, cloud=False)]
        none_policy = lambda t, e, c: None
        register_test_policy("PPO", none_policy)
        recs, util, events = run_policy_v103f(tasks, none_policy,
                                              scenario="E4", state_model=sm, policy_name="ppo_test")
        self.assertTrue(events[0]["unserved"])
        self.assertEqual(events[0]["executed_action"], -1)
        self.assertEqual(events[0]["rejection_reason"], "no_legal_action")
        # 第二个任务有合法动作但策略返回 None → 记录 fallback，不丢弃任务
        self.assertFalse(events[1]["unserved"])
        self.assertTrue(events[1]["forced_fallback"])
        self.assertIn("seed", events[0])
        self.assertIn("simulation_step", events[0])
        self.assertIn("mask_source", events[0])
        self.assertIn("environment_state_hash", events[0])


class TestPolicyContextNoBypass(unittest.TestCase):
    def test_raw_policy_call_rejected_and_internal_refs_blocked(self):
        t = _task()
        edges = [_Pool(1, "edge1"), _Pool(2, "edge2")]
        cloud = _Pool(4, "cloud")
        pols = make_policies_v103f(seed=1, scenario="E4", state_model=RunStateModel(seed=1))
        with self.assertRaises(TypeError):
            pols["greedy_ept"](t, edges, cloud)
        gt, ge, gc = guard_decision("Greedy", t, edges, cloud)
        with self.assertRaises(PermissionError):
            _ = gt._task
        with self.assertRaises(PermissionError):
            _ = ge[0]._pool
        # 旧策略接口经 guard 仍不能读取隐藏字段/内部引用
        from policies import make_policies as make_legacy
        legacy = make_legacy(1)["greedy_ept"]
        layer = legacy(gt, ge, gc)
        self.assertIn(layer, ("local", "edge1", "edge2", "cloud"))
        with self.assertRaises(PermissionError):
            _ = gt._ctx


class TestAllPoliciesIntervention(unittest.TestCase):
    def test_policy_path_audit_six_policy_classes(self):
        from stable_baselines3.common.vec_env import DummyVecEnv
        sm = RunStateModel(seed=7)
        tasks = [
            _task(0, arrival=0.0, local=True, cloud=True, type_key="qa"),
            _task(1, arrival=2.0, local=True, cloud=False),
            _task(2, arrival=4.0, local=True, cloud=False),
            _task(3, arrival=6.0, local=True, cloud=True, type_key="qa"),
        ]
        meta = {"obs_version": OBS_VERSION_V103F, "obs_schema_hash": OBS_SCHEMA_HASH}
        class Dummy:
            obs_meta = meta
            def predict(self, obs, action_masks=None, deterministic=True):
                return int(np.flatnonzero(action_masks)[0]), None
        env = EdgeOffloadEnvV103F(seed=1, scenario="E4", tasks_override=tasks)
        vec = DummyVecEnv([lambda: env])
        dqn = MaskedDQN("MlpPolicy", vec, buffer_size=64, learning_starts=100,
                        batch_size=4, policy_kwargs=dict(net_arch=[16, 16]),
                        seed=1, verbose=0)

        def build(sc):
            base = make_policies_v103f(seed=7, scenario=sc, state_model=sm)
            out = {k: base[k] for k in ("static_rule", "edf", "greedy_ept")}
            out["B3-2"] = make_b3_policies_v103f(seed=7, scenario=sc, state_model=sm)["B3-2"]
            out["PPO"] = make_ppo_policy_v103f(Dummy(), scenario=sc, state_model=sm)
            out["DQN"] = make_dqn_policy_v103f(dqn, scenario=sc, state_model=sm)
            return out

        summary = policy_path_audit(tasks, build("E4"), build("E4-neutral"), sm)
        self.assertEqual(set(summary), {"static_rule", "edf", "greedy_ept",
                                        "B3-2", "PPO", "DQN"})
        for name, s in summary.items():
            self.assertEqual(s["first_mask_diff_index"], 1, name)
            self.assertEqual(s["first_mask_diff_task_id"], 1, name)
            self.assertTrue(s["prefix_equal"], name)
            self.assertTrue(s["mask_diff_only_business"], name)


if __name__ == "__main__":
    unittest.main()
