# -*- coding: utf-8 -*-
"""Day4-PERF 最小性能整改的正负向与缓存失效测试。

覆盖：
- A. AppendOnlyOut：写入入口、原地修改防护、内部存储替换防护、摘要等价与消费者一致；
- B. TaskPhysicalLedger：逐字段/顺序/连续变更/异常退出与独立对照摘要一致；
- C. post-action 复用暂缓批准：仅提供动作执行不修改 Task 物理字段的不变量测试。
"""
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env import AppendOnlyOut, _Pool
from generator import Task
from load_state_model import RunStateModel
from scenario_runner_v103f import (
    TaskPhysicalLedger, _canonical_json_sha256, _task_physical_key,
    runner_physical_state_snapshot, run_policy_v103f, tasks_physical_hash)
from test_policy_fixture import (make_fixture_policy,
                                 make_future_task_mutating_fixture)


def _tasks():
    return [
        Task(tid=0, type_key="qa", arrival=0.0, data_bytes=12000,
             input_tokens=400, output_tokens=80, deadline=8.0, level="L2",
             local_rule_ok=True, cloud_allowed=True, edge_allowed=[True, True],
             output_est=80.0, zone="management", cloud_net=1.0),
        Task(tid=1, type_key="alarm", arrival=1.0, data_bytes=10000,
             input_tokens=300, output_tokens=60, deadline=5.0, level="L1",
             local_rule_ok=True, cloud_allowed=False, edge_allowed=[True, True],
             output_est=60.0, zone="production", cloud_net=1.2),
        Task(tid=2, type_key="alarm", arrival=2.0, data_bytes=11000,
             input_tokens=320, output_tokens=65, deadline=6.0, level="L1",
             local_rule_ok=True, cloud_allowed=False, edge_allowed=[True, True],
             output_est=65.0, zone="production", cloud_net=0.8),
    ]


def _legacy_out_rows(pool):
    """32f73179 旧实现的 out 快照序列化口径（独立对照）。"""
    return [[int(task_.tid), str(layer), round(float(s), 9), round(float(e), 9)]
            for task_, layer, s, e in pool.out]


def _legacy_snapshot(pools, arrivals, t, ai, state_model, scenario, task):
    """32f73179 旧版 runner_physical_state_snapshot 的独立对照实现。"""
    from scenario_runner_v103f import state_hash
    from obs_v103f import scenario_obs_state
    snap = {
        "tasks_physical_sha256": tasks_physical_hash(arrivals),
        "state_model_sha256": state_hash(state_model),
        "time": round(float(t), 9),
        "arrival_index": int(ai),
        "pools": {
            p.layer: {
                "slots": int(p.slots),
                "busy": [[round(float(e), 9), int(tid), int(task_.tid)]
                         for e, tid, task_ in p.busy],
                "pending": [int(task_.tid) for task_ in p.pending],
                "out": _legacy_out_rows(p),
            }
            for p in pools
        },
    }
    if state_model is not None and scenario is not None and task is not None:
        st = scenario_obs_state(scenario, state_model, task.arrival)
        snap["state_model_current"] = {
            "t": round(float(st.t), 9),
            "load_index": round(float(st.load_index), 9),
            "grid_load_level": st.grid_load_level,
            "fault_state": st.fault_state,
            "state": st.state,
        }
        snap["task_physical_sha256"] = _canonical_json_sha256(_task_physical_key(task))
    return snap


class TestAppendOnlyOut(unittest.TestCase):
    def test_append_only_out_blocks_index_and_attribute_mutation(self):
        pool = _Pool(4, "edge1")
        tasks = _tasks()
        for i, task in enumerate(tasks):
            pool._start(task, float(i))

        out = pool.out
        self.assertIsInstance(out, AppendOnlyOut)
        self.assertEqual(len(out), 3)
        with self.assertRaises(TypeError):
            out[0][3] = 999.0
        with self.assertRaises(TypeError):
            out[0:1] = []
        with self.assertRaises(TypeError):
            out.append([tasks[0], "edge1", 0.0, 1.0])
        for name, value in (("_records", []), ("_rows", []), ("_count", 0),
                            ("out_count", 0), ("anything", 1)):
            with self.subTest(name=name), self.assertRaises(AttributeError):
                setattr(out, name, value)
        for forbidden in ("clear", "pop", "remove", "extend", "__setitem__"):
            with self.subTest(forbidden=forbidden):
                self.assertFalse(hasattr(out, forbidden))
        self.assertEqual(out.out_count, 3)

    def test_append_only_out_detects_internal_storage_replacement(self):
        tasks = _tasks()
        pool = _Pool(4, "edge1")
        pool._start(tasks[0], 0.0)
        pool._start(tasks[1], 1.0)
        before = pool.out.out_digest()

        # 旧实现的两个 list 槽已彻底移除；object.__setattr__ 也无法新增槽
        for old_name in ("_AppendOnlyOut__records", "_AppendOnlyOut__rows"):
            with self.subTest(old_name=old_name), self.assertRaises(AttributeError):
                object.__setattr__(pool.out, old_name, [])

        # 单槽替换真实封存状态：锚点身份 O(1) 阻断所有读取/迭代入口
        state = pool.out._AppendOnlyOut__state
        object.__setattr__(pool.out, "_AppendOnlyOut__state",
                           (state[0], state[1], state[2].copy(), state[3], state[4]))
        for call in (lambda: pool.out.out_digest(), lambda: pool.out.out_count,
                     lambda: list(pool.out)):
            with self.assertRaisesRegex(AssertionError, "state anchor tampered"):
                call()

        # 尾行篡改：两槽同换为与 last_row 不一致的 tip，尾校验阻断
        tasks2 = _tasks()
        pool2 = _Pool(4, "edge1")
        pool2._start(tasks2[0], 0.0)
        pool2._start(tasks2[1], 1.0)
        st2 = pool2.out._AppendOnlyOut__state
        tip = st2[0]
        bad_tip = (tip[0], (999, "edge2", 0.5, 1.5), tip[2], tip[3])
        bad = (bad_tip, st2[1], st2[2], st2[3], st2[4])
        object.__setattr__(pool2.out, "_AppendOnlyOut__state", bad)
        object.__setattr__(pool2.out, "_AppendOnlyOut__anchor", bad)
        with self.assertRaisesRegex(AssertionError, "history tail tampered"):
            pool2.out.out_digest()
        with self.assertRaisesRegex(AssertionError, "history tail tampered"):
            list(pool2.out)

        # 未篡改新实例摘要与基线逐字节一致，无误报
        tasks3 = _tasks()
        pool3 = _Pool(4, "edge1")
        pool3._start(tasks3[0], 0.0)
        pool3._start(tasks3[1], 1.0)
        self.assertEqual(pool3.out.out_digest(), before)

    def test_append_only_out_digest_matches_legacy_and_busy_time(self):
        pool = _Pool(4, "edge1")
        tasks = _tasks() * 4
        for i, task in enumerate(tasks):
            pool._start(task, float(i) * 0.5)
        legacy_rows = _legacy_out_rows(pool)
        self.assertEqual(pool.out.out_count, len(legacy_rows))
        # 明确：等价指规范化 JSON 序列化结果的 SHA256 一致，非 Python 对象字节
        self.assertEqual(pool.out.out_digest(),
                         _canonical_json_sha256(legacy_rows))
        expected_busy = sum(e - s for _, _l, s, e in legacy_rows)
        self.assertAlmostEqual(pool.busy_time(), expected_busy)
        self.assertEqual([r[0].tid for r in pool.out], [r[0].tid for r in pool.out])


class TestTaskPhysicalLedger(unittest.TestCase):
    def test_ledger_detects_all_protected_field_changes_and_cache_invalidation(self):
        cases = (
            ("current deadline", 0, "deadline", 99.0),
            ("future deadline", 1, "deadline", 105.0),
            ("future cloud_net", 2, "cloud_net", 3.7),
            ("future data_bytes", 1, "data_bytes", 54321),
        )
        for label, tid, field, new_value in cases:
            with self.subTest(label=label):
                tasks = _tasks()
                ledger = TaskPhysicalLedger(tasks)
                baseline = tasks_physical_hash(tasks)
                self.assertEqual(ledger.digest(), baseline)
                self.assertEqual(ledger.rebuild_count, 1)

                old = getattr(tasks[tid], field)
                setattr(tasks[tid], field, new_value)
                self.assertNotEqual(ledger.digest(), baseline,
                                    f"{label} 必须被检出")
                self.assertEqual(ledger.digest(), tasks_physical_hash(tasks),
                                 "缓存失效后摘要必须与原始独立实现一致")
                self.assertEqual(ledger.rebuild_count, 2)

                setattr(tasks[tid], field, old)
                self.assertEqual(ledger.digest(), baseline,
                                 "恢复原值后摘要必须回到基线")
                self.assertEqual(ledger.rebuild_count, 3)

    def test_ledger_detects_task_order_change(self):
        tasks = _tasks()
        order = list(tasks)
        ledger = TaskPhysicalLedger(order)
        baseline = ledger.digest()
        order.reverse()
        self.assertNotEqual(ledger.digest(), baseline)
        self.assertEqual(ledger.digest(), tasks_physical_hash(order))
        self.assertEqual(ledger.rebuild_count, 2)

    def test_ledger_modify_and_restore_within_one_call_observability_boundary(self):
        """单次调用内改后恢复：前后快照一致，属既有观测边界，不产生误报也不扩大声称覆盖。"""
        tasks = _tasks()
        ledger = TaskPhysicalLedger(tasks)
        baseline = ledger.digest()
        old = tasks[1].deadline
        tasks[1].deadline = old + 50.0
        tasks[1].deadline = old
        self.assertEqual(ledger.digest(), baseline)
        self.assertEqual(ledger.rebuild_count, 1)

    def test_ledger_consecutive_changes_no_stale_digest(self):
        tasks = _tasks()
        ledger = TaskPhysicalLedger(tasks)
        edits = ((1, "deadline", 12.0), (2, "cloud_net", 2.5),
                 (0, "data_bytes", 7777), (1, "deadline", 13.5))
        for idx, (tid, field, value) in enumerate(edits, start=1):
            with self.subTest(step=idx):
                setattr(tasks[tid], field, value)
                self.assertEqual(ledger.digest(), tasks_physical_hash(tasks))
                self.assertEqual(ledger.rebuild_count, 1 + idx)
                self.assertEqual(ledger.compare_count, idx)

    def test_policy_mutates_future_task_then_raises_is_detected(self):
        from unittest.mock import patch

        sm = RunStateModel(seed=1)
        tasks = _tasks()
        target = tasks[1]
        new_deadline = target.deadline + 100.0
        attack = make_future_task_mutating_fixture(
            "Greedy", tasks, target_tid=1, field="deadline",
            value=new_deadline, raise_after=True)
        with patch("scenario_runner_v103f._event_record") as rec_mock, \
             patch.object(_Pool, "offer") as offer_mock:
            with self.assertRaises(AssertionError) as ctx:
                run_policy_v103f(tasks, attack, scenario="E4",
                                 state_model=sm, policy_name="Greedy",
                                 collect_events=True)
        err = ctx.exception
        self.assertIn("policy mutated physical environment", str(err))
        self.assertIn("policy='Greedy'", str(err))
        self.assertIn("task_id=0", str(err))
        self.assertIn("stage=policy_call", str(err))
        self.assertIsInstance(err.__cause__, RuntimeError)
        self.assertEqual(str(err.__cause__),
                         "deliberate policy failure after future task mutation")
        self.assertEqual(target.deadline, new_deadline)
        self.assertEqual(rec_mock.call_count, 0)
        self.assertEqual(offer_mock.call_count, 0)


class TestIndependentComparisonAndPostActionInvariant(unittest.TestCase):
    def test_optimized_snapshot_matches_legacy_digest(self):
        sm = RunStateModel(seed=1)
        tasks = sorted(_tasks(), key=lambda x: (x.arrival, x.tid))
        pools = [_Pool(1, "edge1"), _Pool(2, "edge2"), _Pool(4, "cloud")]
        for i, task in enumerate(tasks):
            pools[i % 3]._start(task, float(i))
        ledger = TaskPhysicalLedger(tasks)
        new_snap = runner_physical_state_snapshot(
            pools, tasks, 2.0, 2, state_model=sm, scenario="E4",
            task=tasks[0], task_ledger=ledger)
        old_snap = _legacy_snapshot(pools, tasks, 2.0, 2, sm, "E4", tasks[0])

        for key in old_snap:
            if key == "pools":
                continue
            self.assertEqual(new_snap[key], old_snap[key], f"key {key} changed")
        self.assertEqual(set(new_snap), set(old_snap))
        for layer in old_snap["pools"]:
            old_pool = old_snap["pools"][layer]
            new_pool = new_snap["pools"][layer]
            self.assertEqual(set(new_pool) - {"out_count", "out_sha256"},
                             set(old_pool) - {"out"})
            for key in old_pool:
                if key != "out":
                    self.assertEqual(new_pool[key], old_pool[key])
            self.assertEqual(new_pool["out_sha256"],
                             _canonical_json_sha256(old_pool["out"]))
            self.assertEqual(new_pool["out_count"], len(old_pool["out"]))
        # 完整快照摘要差异仅来自 out 列表→摘要字段的结构替换，任务物理哈希逐字节一致
        self.assertEqual(new_snap["tasks_physical_sha256"],
                         old_snap["tasks_physical_sha256"])
        self.assertEqual(ledger.digest(), tasks_physical_hash(tasks))

    def test_action_execution_does_not_mutate_task_physical_fields(self):
        """post-action 复用暂缓批准：仅证明当前动作执行路径不改 Task 物理字段。

        源码路径：run_policy_v103f 动作分支仅 local_out.append / _Pool.offer；
        _Pool._start/_sort/dispatch/drain 只读取 task 字段并重排 pool.pending，
        不写 task；_event_record 与 scenario_obs_state 只读 task 字段。
        本测试通过三阶段快照 spy 独立验证不变量，不实施哈希复用。
        """
        sm = RunStateModel(seed=1)
        tasks = _tasks()
        policy = make_fixture_policy("Greedy", "force_cloud")
        real_snap = runner_physical_state_snapshot
        calls = []

        def spy(*args, **kwargs):
            snap = real_snap(*args, **kwargs)
            calls.append(snap)
            return snap

        with patch("scenario_runner_v103f.runner_physical_state_snapshot",
                   side_effect=spy):
            _, _, events = run_policy_v103f(
                tasks, policy, scenario="E4", state_model=sm,
                policy_name="Greedy", collect_events=True)
        self.assertEqual(len(calls), 3 * len(events))
        for i, ev in enumerate(events):
            pre, post_policy, post_action = calls[3 * i:3 * i + 3]
            self.assertEqual(post_policy["tasks_physical_sha256"],
                             post_action["tasks_physical_sha256"],
                             "动作执行阶段不得改变任务物理摘要")
            self.assertEqual(post_policy["task_physical_sha256"],
                             post_action["task_physical_sha256"])
            self.assertEqual([_task_physical_key(t) for t in tasks],
                             [_task_physical_key(t) for t in _tasks()],
                             "任务物理字段集合须与运行起点一致")
        self.assertGreater(
            sum(sum(ev["post_state_snapshot"]["pools"][layer]["out_count"]
                    for layer in ("edge1", "edge2", "cloud"))
                for ev in events),
            0, "动作执行应产生 out 记录（摘要增长但任务物理键不变）")


if __name__ == "__main__":
    unittest.main()
