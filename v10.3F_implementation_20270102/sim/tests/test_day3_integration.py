# -*- coding: utf-8 -*-
"""Day 3 集成测试：D3-0 评估/loader、D3-1 配对、D3-2 Mask、D3-3 日志、D3-4 PolicyContext。"""
import os
import sys
import unittest

import numpy as np
import torch as th

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator import Task
from env import _Pool
from load_state_model import RunStateModel
from obs_v103f import OBS_VERSION_V103F, OBS_SCHEMA_HASH
from gym_env_v103f import EdgeOffloadEnvV103F
from policies_v103f import make_policies_v103f, make_b3_policies_v103f, legal_layers
from scenario_runner_v103f import (make_paired_e4_neutral, assert_pair_contract,
                                   pair_audit, run_policy_v103f)
from evaluate_v103f import evaluate_v103f, load_dqn_v103f
from eval_v103f import make_ppo_policy_v103f
from masked_dqn import MaskedDQN, masked_target_max
from policy_context import (PolicyContext, check_same_information_set,
                            guard_decision, register_test_policy)


def _task(tid=0, arrival=0.0, local=False, cloud=False, edge=(True, True), type_key="alarm"):
    return Task(tid=tid, type_key=type_key, arrival=arrival, data_bytes=10000,
                input_tokens=300, output_tokens=60, deadline=5.0,
                level="L1" if type_key != "qa" else "L2",
                local_rule_ok=local, cloud_allowed=cloud, edge_allowed=edge,
                output_est=60.0)


class DummyModel:
    def __init__(self, meta):
        self.obs_meta = meta
    def predict(self, obs, action_masks=None, deterministic=True):
        return int(np.flatnonzero(action_masks)[0]), None


class TestD3_0(unittest.TestCase):
    def test_evaluate_v103f_smoke(self):
        rows, events = evaluate_v103f("E4", seeds=(1,), load_mult=0.2,
                                      policies=("greedy_ept",))
        self.assertEqual(len(rows), 1)
        self.assertTrue(events)
        self.assertEqual(rows[0]["obs_version"], OBS_VERSION_V103F)
        self.assertEqual(rows[0]["obs_schema_hash"], OBS_SCHEMA_HASH)

    def test_dqn_loader_rejects_old_meta(self):
        here = os.path.dirname(os.path.abspath(__file__))
        # golden_v10.json 不是 26D metadata → 必须在 DQN.load 前被拒绝
        with self.assertRaises(RuntimeError):
            load_dqn_v103f("nonexistent.zip", os.path.join(here, "golden_v10.json"))
        with self.assertRaises(RuntimeError):
            load_dqn_v103f("nonexistent.zip", os.path.join(here, "no_such_meta.json"))


class TestD3_1(unittest.TestCase):
    def test_pair_contract_and_tamper(self):
        sm = RunStateModel(seed=42)
        tasks = [_task(0, cloud=False), _task(1, cloud=True, type_key="qa")]
        e4, neu, audit = make_paired_e4_neutral(seed=42, load_mult=0.5, state_model=sm, tasks=tasks)
        self.assertTrue(assert_pair_contract(e4, neu, audit))
        obs_e4, _ = e4.reset()
        obs_neu, _ = neu.reset()
        self.assertTrue(np.allclose(obs_e4[:25], obs_neu[:25]))
        self.assertEqual(float(obs_e4[25]), 0.0)
        self.assertEqual(float(obs_neu[25]), 1.0)
        self.assertTrue(e4.tasks is not neu.tasks)
        # 篡改一条任务属性，配对审计必须失败
        neu.tasks[0].deadline += 1.0
        audit_bad = pair_audit(e4, neu, sm)
        with self.assertRaises(AssertionError):
            assert_pair_contract(e4, neu, audit_bad)

    def test_pair_independent_objects(self):
        e4, neu, audit = make_paired_e4_neutral(seed=1, load_mult=0.3)
        self.assertIsNot(e4.tasks, neu.tasks)
        self.assertIsNot(e4.chains, neu.chains)
        self.assertIsNot(e4.state_model, neu.state_model)


class TestD3_2(unittest.TestCase):
    def _pools(self):
        return [_Pool(k, f"edge{i+1}") for i, k in enumerate((1, 2))], _Pool(4, "cloud")

    def test_rules_cannot_choose_cloud_when_disallowed(self):
        t = _task(local=True, cloud=False)
        sm = RunStateModel(seed=1)
        edges, cloud = self._pools()
        legal, _m, _s = legal_layers(t, "E4", sm)
        self.assertNotIn("cloud", legal)
        gt, ge, gc = guard_decision("Greedy", t, edges, cloud)
        pols = make_policies_v103f(seed=1, scenario="E4", state_model=sm)
        for name, fn in pols.items():
            layer = fn(gt, ge, gc)
            self.assertNotEqual(layer, "cloud", name)
            self.assertIn(layer, legal, name)
        for name, fn in make_b3_policies_v103f(seed=1, scenario="E4", state_model=sm).items():
            layer = fn(gt, ge, gc)
            self.assertNotEqual(layer, "cloud", name)
            self.assertIn(layer, legal, name)

    def test_missing_cloud_allowed_raises(self):
        t = _task(local=True)
        t.cloud_allowed = None
        with self.assertRaises(ValueError):
            legal_layers(t, "E4", RunStateModel(seed=1))

    def test_ppo_all_false_mask_returns_none_without_sampling(self):
        meta = {"obs_version": OBS_VERSION_V103F, "obs_schema_hash": OBS_SCHEMA_HASH}
        class Never(DummyModel):
            def predict(self, *a, **k):
                raise AssertionError("should not sample when mask all False")
        fn2 = make_ppo_policy_v103f(Never(meta), scenario="E4")
        t = _task(local=False, cloud=False, edge=(False, False))
        edges, cloud = self._pools()
        gt, ge, gc = guard_decision("Greedy", t, edges, cloud)
        self.assertIsNone(fn2(gt, ge, gc))

    def test_masked_target_and_online(self):
        q = th.tensor([[10., 9., 8., 100.], [1., 2., 3., 4.]])
        m = th.tensor([[1, 1, 1, 0], [0, 0, 0, 0]])
        out = masked_target_max(q, m).tolist()
        self.assertEqual(out[0], 10.0)
        self.assertEqual(out[1], 0.0)
        # 真实 MaskedDQN 在线/训练 smoke：非法动作不能执行、next_mask 进入 replay
        from stable_baselines3.common.vec_env import DummyVecEnv
        tasks = [_task(0, local=True, cloud=False), _task(1, local=True, cloud=False),
                 _task(2, local=True, cloud=True)]
        env = EdgeOffloadEnvV103F(seed=1, scenario="E4", tasks_override=tasks)
        vec = DummyVecEnv([lambda: env])
        obs = vec.reset()
        model = MaskedDQN("MlpPolicy", vec, buffer_size=100, learning_starts=2,
                          batch_size=2, train_freq=1, gradient_steps=1,
                          target_update_interval=5, policy_kwargs=dict(net_arch=[16, 16]),
                          seed=1, verbose=0)
        action, _ = model.predict(obs, deterministic=True)
        self.assertTrue(bool(vec.env_method("action_masks")[0][int(action[0])]))
        model.learn(total_timesteps=6)
        self.assertGreater(model._n_calls, 0)


class TestD3_3(unittest.TestCase):
    def test_events_illegal_and_unserved(self):
        sm = RunStateModel(seed=1)
        tasks = [_task(0, local=True, cloud=False), _task(1, local=False, cloud=False, edge=(False, False))]
        # 非法请求 → 记录回退（测试夹具显式登记到可信注册表）
        bad_cloud = lambda t, e, c: "cloud"
        register_test_policy("Greedy", bad_cloud)
        _, _, ev = run_policy_v103f(tasks[:1], bad_cloud, scenario="E4",
                                    state_model=sm, policy_name="Greedy")
        self.assertEqual(ev[0]["requested_action"], 3)
        self.assertTrue(ev[0]["forced_fallback"])
        self.assertNotEqual(ev[0]["executed_action"], 3)
        # 无合法动作 → unserved，不随机执行
        _, _, ev2 = run_policy_v103f(tasks[1:], bad_cloud, scenario="E4",
                                     state_model=sm, policy_name="Greedy")
        self.assertTrue(ev2[0]["unserved"])
        self.assertEqual(ev2[0]["executed_action"], -1)
        # 正常合法动作
        ok_edge = lambda t, e, c: "edge1"
        register_test_policy("Greedy", ok_edge)
        _, _, ev3 = run_policy_v103f(tasks[:1], ok_edge, scenario="E4",
                                     state_model=sm, policy_name="Greedy")
        self.assertFalse(ev3[0]["forced_fallback"])
        self.assertFalse(ev3[0]["unserved"])


class TestD3_4(unittest.TestCase):
    def test_policy_context_permissions(self):
        self.assertTrue(check_same_information_set(["DQN", "Greedy", "B3", "EDF", "Static"]))
        ctx = PolicyContext("DQN")
        self.assertTrue(ctx.require("task.output_est"))
        self.assertTrue(ctx.require("pool.busy_frac"))
        with self.assertRaises(PermissionError):
            ctx.require("task.output_tokens")
        with self.assertRaises(PermissionError):
            ctx.require("pool.busy_count_true")
        from env import _PoolView
        from obs_view import PoolFeat
        v = _PoolView(_Pool(2, "edge1"), PoolFeat(0.5, 1, 1), 0.0)
        with self.assertRaises(PermissionError):
            v.busy_count()


if __name__ == "__main__":
    unittest.main()
