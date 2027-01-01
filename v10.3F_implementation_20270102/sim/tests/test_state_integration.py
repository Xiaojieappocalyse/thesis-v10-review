# -*- coding: utf-8 -*-
"""D2-3 / T2：generator 状态条件化、旧调用兼容与独立 RNG 子流。"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator import generate, _apply_scenario_fields
from load_state_model import RunStateModel, StateSnapshot


def sig(tasks):
    return [(t.tid, t.type_key, round(t.arrival, 9), t.data_bytes,
             t.input_tokens, t.output_tokens, round(t.deadline, 9),
             t.level, t.local_rule_ok, round(t.tf1, 9), round(t.tf2, 9),
             round(t.cloud_net, 9), t.output_est) for t in tasks]


def alarm_sig(tasks):
    return [x for x in sig(tasks) if x[1] == "alarm"]


def attr_sig(tasks, kind=None):
    """不含 tid 的属性签名（tid 会随告警数量顺序变化，不属于流属性）。"""
    out = []
    for t in tasks:
        if kind is not None and t.type_key != kind:
            continue
        out.append((t.type_key, round(t.arrival, 9), t.data_bytes,
                    t.input_tokens, t.output_tokens, round(t.deadline, 9),
                    t.level, t.local_rule_ok, round(t.tf1, 9), round(t.tf2, 9),
                    round(t.cloud_net, 9), t.output_est))
    return out


def non_alarm_sig(tasks):
    return [x for x in [
        (t.type_key, round(t.arrival, 9), t.data_bytes, t.input_tokens,
         t.output_tokens, round(t.deadline, 9), t.level, t.local_rule_ok,
         round(t.tf1, 9), round(t.tf2, 9), round(t.cloud_net, 9), t.output_est)
        for t in tasks if t.type_key != "alarm"]]


class _ConstState:
    """仅实现 generator 所需 arrival_multiplier 的测试替身。"""
    def __init__(self, m):
        self.m = float(m)
    def arrival_multiplier(self, t):
        return self.m


class TestStateIntegration(unittest.TestCase):
    def test_legacy_e0_e1_task_rng_sequence(self):
        legacy = generate(7, load_mult=1.0, burst_mult=1.0)
        e0 = generate(7, load_mult=1.0, burst_mult=1.0, scenario="E0")
        e1 = generate(7, load_mult=1.0, burst_mult=1.0, scenario="E1")
        self.assertEqual(sig(legacy), sig(e0))
        self.assertEqual(sig(legacy), sig(e1))
        # E1 场景字段显式赋值
        for t in e1:
            self.assertIsNotNone(t.cloud_allowed)
            if t.type_key in ("alarm", "inspection"):
                self.assertFalse(t.cloud_allowed)
                self.assertEqual(t.zone, "production")
            else:
                self.assertTrue(t.cloud_allowed)

    def test_state_required_for_e3_e4(self):
        for sc in ("E3", "E4", "E4-neutral"):
            with self.assertRaises(ValueError):
                generate(7, scenario=sc)
        with self.assertRaises(ValueError):
            generate(7, scenario="E2")

    def test_state_affects_alarm_only(self):
        low = _ConstState(1.0)
        high = _ConstState(5.0)
        a = generate(7, load_mult=1.0, burst_mult=1.0, scenario="E3", state_model=low)
        b = generate(7, load_mult=1.0, burst_mult=1.0, scenario="E3", state_model=high)
        self.assertEqual(non_alarm_sig(a), non_alarm_sig(b))
        self.assertGreater(len(alarm_sig(b)), len(alarm_sig(a)))

    def test_state_replay_deterministic(self):
        m = RunStateModel(seed=123)
        a = generate(7, scenario="E4", state_model=m)
        b = generate(7, scenario="E4", state_model=RunStateModel(seed=123))
        self.assertEqual(sig(a), sig(b))
        self.assertEqual([(t.zone, t.cloud_allowed) for t in a],
                         [(t.zone, t.cloud_allowed) for t in b])
        # E4-neutral 与 E4 同任务生成（场景字段相同；实际配对由 runner 共享不可变 trace）
        c = generate(7, scenario="E4-neutral", state_model=RunStateModel(seed=123))
        self.assertEqual(sig(a), sig(c))

    def test_different_state_models_change_alarm_only(self):
        a = generate(7, scenario="E4", state_model=RunStateModel(seed=1))
        b = generate(7, scenario="E4", state_model=RunStateModel(seed=2))
        self.assertEqual(non_alarm_sig(a), non_alarm_sig(b))
        self.assertNotEqual(alarm_sig(a), alarm_sig(b))


if __name__ == "__main__":
    unittest.main()
