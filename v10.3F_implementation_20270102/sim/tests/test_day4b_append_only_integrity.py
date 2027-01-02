# -*- coding: utf-8 -*-
"""DEF-PERF-01 WP5-C1 正式负向测试（T-01–T-13）。

覆盖批准设计 v2 的完整性边界、入口矩阵、链遍历终止性、行快照/Task.tid 生命周期、
与真实 _Pool.busy_time()/runner_physical_state_snapshot() 的集成，以及消费者语义。

T-04 docstring 强制标注 T3 边界：O(1) 不承诺防同进程自洽伪造；本用例仅验证
verify_full() 能检出“改内容但照抄摘要/结构不一致”的伪造。
"""
import hashlib
import json
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env import AppendOnlyOut, _Pool
from generator import Task
from load_state_model import RunStateModel
from scenario_runner_v103f import runner_physical_state_snapshot


def _task(tid, **overrides):
    kwargs = dict(
        tid=tid, type_key="qa", arrival=float(tid) * 0.5, data_bytes=12000,
        input_tokens=400, output_tokens=80, deadline=float(tid) * 0.5 + 10.0,
        level="L2", local_rule_ok=True, cloud_allowed=True,
        edge_allowed=[True, True], output_est=80.0, zone="management",
        cloud_net=1.0)
    kwargs.update(overrides)
    return Task(**kwargs)


def fresh(n=3):
    out = AppendOnlyOut()
    records = []
    for i in range(n):
        rec = (_task(i), "edge1", float(i), float(i) + 1.0)
        out.append(rec)
        records.append(rec)
    return out, records


def legacy_rows(records):
    return [[int(t.tid), str(layer), round(float(s), 9), round(float(e), 9)]
            for t, layer, s, e in records]


def legacy_digest_from_rows(rows):
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def busy_time(out):
    return sum(e - s for _, _l, s, e in out)


def snapshot_like(out):
    return {"out_count": out.out_count, "out_sha256": out.out_digest()}


ENTRY_FUNCS = {
    "E1_iter_call": lambda o: iter(o),
    "E2_out_count": lambda o: o.out_count,
    "E3_out_digest": lambda o: o.out_digest(),
    "E4_len": lambda o: len(o),
    "E5_list": lambda o: list(o),
    "E6_getitem_1": lambda o: o[1],
    "E7_getitem_neg1": lambda o: o[-1],
    "E8_getitem_slice": lambda o: o[0:2],
    "E9_busy_time": lambda o: busy_time(o),
    "E10_snapshot_like": lambda o: snapshot_like(o),
    "E11_append": lambda o: o.append((_task(999), "edge2", 99.0, 100.0)),
    "E12_verify_full": lambda o: o.verify_full(),
}


def state_of(out):
    return out._AppendOnlyOut__state


def set_both_slots(out, state):
    object.__setattr__(out, "_AppendOnlyOut__state", state)
    object.__setattr__(out, "_AppendOnlyOut__anchor", state)


def chain_nodes(tip):
    nodes = []
    node = tip
    while node is not None:
        nodes.append(node)
        node = node[3]
    nodes.reverse()
    return nodes


def link_pairs(pairs):
    node = None
    for idx, (record, row) in enumerate(pairs, start=1):
        node = (record, row, idx, node)
    return node


class TestAppendOnlyOutFormalNegative(unittest.TestCase):
    def _assert_all_entries_blocked(self, make_tampered, regex, tag):
        for label, func in ENTRY_FUNCS.items():
            with self.subTest(tag=tag, entry=label):
                out = make_tampered()
                with self.assertRaisesRegex(AssertionError, regex,
                                            msg=f"{tag}/{label}"):
                    func(out)

    def test_T01_T02a_T03_legacy_names_and_structural_mutation_blocked(self):
        out, _records = fresh(3)
        before = out.out_digest()
        for old_name in ("_AppendOnlyOut__records", "_AppendOnlyOut__rows"):
            with self.subTest(old_name=old_name):
                self.assertFalse(hasattr(out, old_name))
                with self.assertRaises(AttributeError):
                    object.__setattr__(out, old_name, [])
        for name in ("_records", "_rows", "_count", "out_count", "anything"):
            with self.subTest(name=name), self.assertRaises(AttributeError):
                setattr(out, name, [])
        for forbidden in ("clear", "pop", "remove", "extend", "__setitem__"):
            self.assertFalse(hasattr(out, forbidden))
        with self.assertRaises(TypeError):
            out[0][3] = 999.0
        with self.assertRaises(TypeError):
            out[0:1] = []
        with self.assertRaises(TypeError):
            out.append([_task(9), "edge1", 0.0, 1.0])
        with self.assertRaises(TypeError):
            state_of(out)[0] = None
        with self.assertRaises(TypeError):
            state_of(out)[0][0] = None
        # 槽内不存在任何可变 list/dict/bytearray（递归检查 state 与节点链）
        slots = ("_AppendOnlyOut__state", "_AppendOnlyOut__anchor")
        values = [object.__getattribute__(out, s) for s in slots]
        for value in values:
            self.assertNotIsInstance(value, (list, dict, bytearray))
        node = state_of(out)[0]
        while node is not None:
            self.assertIs(type(node[0]), tuple)
            self.assertIs(type(node[1]), tuple)
            self.assertNotIsInstance(node[3], (list, dict, bytearray))
            node = node[3]
        self.assertEqual(out.out_digest(), before)

    def test_T02b_single_slot_state_or_anchor_replacement_blocked(self):
        def make_state():
            out, _ = fresh(3)
            st = state_of(out)
            object.__setattr__(out, "_AppendOnlyOut__state",
                               (st[0], st[1], st[2].copy(), st[3], st[4]))
            return out

        def make_anchor():
            out, _ = fresh(3)
            st = state_of(out)
            object.__setattr__(out, "_AppendOnlyOut__anchor",
                               (st[0], st[1], st[2].copy(), st[3], st[4]))
            return out

        self._assert_all_entries_blocked(make_state, "state anchor tampered", "state_slot")
        self._assert_all_entries_blocked(make_anchor, "state anchor tampered", "anchor_slot")

    def test_T04_double_slot_copied_digest_forgery_T3_boundary(self):
        """T-04（T3 边界）：双槽同换 + 照抄摘要。

        同进程任意代码若同时重写 __state/__anchor 并自洽重算全部元数据，O(1) 不防御；
        本用例验证照抄摘要型伪造可被 verify_full()（O(N)）检出，不宣称 O(1) 可阻断。
        """
        out, _ = fresh(3)
        st = state_of(out)
        original_digest = st[3]
        nodes = chain_nodes(st[0])
        pairs = [(n[0], n[1]) for n in nodes]
        forged_rec = (_task(999), "edge2", 0.5, 1.5)
        forged_row = (999, "edge2", 0.5, 1.5)
        pairs[1] = (forged_rec, forged_row)
        forged_tip = link_pairs(pairs)
        set_both_slots(out, (forged_tip, st[1], st[2], st[3], st[4]))
        # 显式记录 T3 边界：O(1) 摘要读取只返回照抄的摘要
        self.assertEqual(out.out_digest(), original_digest)
        with self.assertRaisesRegex(AssertionError, "history content/digest mismatch"):
            out.verify_full()

        # 只改 record 不改存储 row：遍历/审计必须阻断（结构不一致）
        out2, _ = fresh(3)
        st2 = state_of(out2)
        nodes2 = chain_nodes(st2[0])
        pairs2 = [(n[0], n[1]) for n in nodes2]
        pairs2[1] = (forged_rec, pairs2[1][1])
        tip2 = link_pairs(pairs2)
        set_both_slots(out2, (tip2, st2[1], st2[2], st2[3], st2[4]))
        with self.assertRaisesRegex(AssertionError, "history record/row inconsistent"):
            list(out2)
        with self.assertRaisesRegex(AssertionError, "history record/row inconsistent"):
            out2.verify_full()

    def test_T05a_hasher_injection_all_entries(self):
        def make():
            out, _ = fresh(3)
            state_of(out)[2].update(b"tamper")
            return out

        self._assert_all_entries_blocked(make, "record/digest inconsistent", "hasher")

    def test_T05b_digest_field_mismatch_all_entries(self):
        def make():
            out, _ = fresh(3)
            st = state_of(out)
            set_both_slots(out, (st[0], st[1], st[2], "0" * 64, st[4]))
            return out

        self._assert_all_entries_blocked(make, "record/digest inconsistent", "digest")

    def test_T05c_tail_and_record_row_inconsistency_all_entries(self):
        def make_tail_row():
            out, _ = fresh(3)
            st = state_of(out)
            tip = st[0]
            bad_tip = (tip[0], (999, "edge2", 0.5, 1.5), tip[2], tip[3])
            set_both_slots(out, (bad_tip, st[1], st[2], st[3], st[4]))
            return out

        def make_tip_record():
            out, _ = fresh(3)
            st = state_of(out)
            tip = st[0]
            rec = tip[0]
            bad_rec = (rec[0], rec[1], rec[2], 999.0)
            bad_tip = (bad_rec, tip[1], tip[2], tip[3])
            set_both_slots(out, (bad_tip, st[1], st[2], st[3], st[4]))
            return out

        def make_bad_row_type():
            out, _ = fresh(3)
            st = state_of(out)
            tip = st[0]
            bad_row = ("not_int", "edge1", 0.0, 1.0)
            bad_tip = (tip[0], bad_row, tip[2], tip[3])
            set_both_slots(out, (bad_tip, st[1], st[2], st[3], bad_row))
            return out

        self._assert_all_entries_blocked(make_tail_row, "history tail tampered", "tail_row")
        self._assert_all_entries_blocked(make_tip_record,
                                         "history record/row inconsistent", "tip_record")
        self._assert_all_entries_blocked(make_bad_row_type,
                                         "history row malformed", "row_type")

    def test_T05d_T05e_count_index_state_shape_all_entries(self):
        def make_tip_index():
            out, _ = fresh(3)
            st = state_of(out)
            tip = st[0]
            set_both_slots(out, ((tip[0], tip[1], 2, tip[3]), 3,
                                 st[2], st[3], st[4]))
            return out

        def make_count():
            out, _ = fresh(3)
            st = state_of(out)
            set_both_slots(out, (st[0], 2, st[2], st[3], st[4]))
            return out

        def make_negative():
            out, _ = fresh(3)
            st = state_of(out)
            set_both_slots(out, (None, -1, st[2], st[3], st[4]))
            return out

        def make_bool_count():
            out, _ = fresh(3)
            st = state_of(out)
            set_both_slots(out, (st[0], True, st[2], st[3], st[4]))
            return out

        def make_empty_bad():
            out = AppendOnlyOut()
            st = state_of(out)
            fake_tip = ((_task(0), "edge1", 0.0, 1.0),
                        (0, "edge1", 0.0, 1.0), 0, None)
            set_both_slots(out, (fake_tip, 0, st[2], st[3], (0, "edge1", 0.0, 1.0)))
            return out

        def make_list():
            out, _ = fresh(3)
            set_both_slots(out, [])
            return out

        def make_len4():
            out, _ = fresh(3)
            st = state_of(out)
            set_both_slots(out, (st[0], st[1], st[2], st[3]))
            return out

        self._assert_all_entries_blocked(make_tip_index, "history length tampered", "tip_index")
        self._assert_all_entries_blocked(make_count, "history length tampered", "count_mismatch")
        self._assert_all_entries_blocked(make_negative, "history count tampered", "count_neg")
        self._assert_all_entries_blocked(make_bool_count, "history count tampered", "count_bool")
        self._assert_all_entries_blocked(make_empty_bad, "empty state tampered", "empty_bad")
        self._assert_all_entries_blocked(make_list, "state malformed", "state_list")
        self._assert_all_entries_blocked(make_len4, "state malformed", "state_len4")

    def test_T11_chain_traversal_termination_and_structure(self):
        # (a) 断链：声称 3 条，实际链长 1
        out, _ = fresh(3)
        st = state_of(out)
        tip = st[0]
        broken_tip = (tip[0], tip[1], tip[2], None)
        set_both_slots(out, (broken_tip, st[1], st[2], st[3], st[4]))
        self.assertEqual(out.out_count, 3)  # O(1) 只校验 tip，不遍历全链
        for fn in (lambda: iter(out), lambda: list(out), lambda: out[0],
                   lambda: busy_time(out), lambda: out.verify_full()):
            with self.assertRaisesRegex(AssertionError, "history length tampered"):
                fn()

        # (b) 节点序号错乱：中间 index 重复
        out, _ = fresh(3)
        st = state_of(out)
        nodes = chain_nodes(st[0])
        n0 = (nodes[0][0], nodes[0][1], 1, None)
        n1_bad = (nodes[1][0], nodes[1][1], 1, n0)
        tip = (nodes[2][0], nodes[2][1], 3, n1_bad)
        set_both_slots(out, (tip, 3, st[2], st[3], nodes[2][1]))
        for fn in (lambda: list(out), lambda: out.verify_full()):
            with self.assertRaisesRegex(AssertionError, "history node index tampered"):
                fn()

        # (c) 超长链：count=2 但实际可走 3 个节点，命中步数上限（终止性保护）
        out, _ = fresh(3)
        st = state_of(out)
        nodes = chain_nodes(st[0])
        n0 = (nodes[0][0], nodes[0][1], 1, None)
        n1 = (nodes[1][0], nodes[1][1], 1, n0)
        tip = (nodes[2][0], nodes[2][1], 2, n1)
        set_both_slots(out, (tip, 2, st[2], st[3], nodes[2][1]))
        self.assertEqual(out.out_count, 2)
        for fn in (lambda: list(out), lambda: out.verify_full()):
            with self.assertRaisesRegex(AssertionError, "cycle or length tampered"):
                fn()

        # (d) prev 非 tuple
        out, _ = fresh(3)
        st = state_of(out)
        tip = st[0]
        set_both_slots(out, ((tip[0], tip[1], tip[2], []), 3,
                             st[2], st[3], st[4]))
        for fn in (lambda: list(out), lambda: out.verify_full()):
            with self.assertRaisesRegex(AssertionError, "history node malformed"):
                fn()

    def test_T06_real_pool_busy_time_and_runner_snapshot_blocked(self):
        sm = RunStateModel(seed=1)
        tasks = [_task(i) for i in range(3)]
        base_pool = _Pool(2, "edge1")
        for i, task in enumerate(tasks):
            base_pool._start(task, float(i))
        self.assertGreater(base_pool.busy_time(), 0.0)
        baseline_snap = runner_physical_state_snapshot(
            [base_pool], tasks, 0.0, 0, state_model=sm, scenario="E4", task=tasks[0])
        self.assertIn("pools", baseline_snap)

        def tampered_pool(kind):
            pool = _Pool(2, "edge1")
            for i, task in enumerate(tasks):
                pool._start(task, float(i))
            out = pool.out
            if kind == "anchor":
                object.__setattr__(out, "_AppendOnlyOut__anchor", ())
            elif kind == "hasher":
                state_of(out)[2].update(b"x")
            elif kind == "tail":
                st = state_of(out)
                tip = st[0]
                bad_tip = (tip[0], (77, "edge1", 0.0, 1.0), tip[2], tip[3])
                set_both_slots(out, (bad_tip, st[1], st[2], st[3], st[4]))
            else:
                raise ValueError(kind)
            return pool

        expected = {"anchor": "state anchor tampered",
                    "hasher": "record/digest inconsistent",
                    "tail": "history tail tampered"}
        for kind, regex in expected.items():
            with self.subTest(kind=kind, entry="pool.busy_time"):
                pool = tampered_pool(kind)
                with self.assertRaisesRegex(AssertionError, regex):
                    pool.busy_time()
            with self.subTest(kind=kind, entry="runner_snapshot"):
                pool = tampered_pool(kind)
                with self.assertRaisesRegex(AssertionError, regex):
                    runner_physical_state_snapshot(
                        [pool], tasks, 0.0, 0, state_model=sm,
                        scenario="E4", task=tasks[0])


class TestAppendOnlyOutFormalPositive(unittest.TestCase):
    def test_T07_digest_matches_legacy_many_appends(self):
        out = AppendOnlyOut()
        self.assertEqual(out.out_count, 0)
        self.assertEqual(out.out_digest(), hashlib.sha256(b"[]").hexdigest())
        self.assertTrue(out.verify_full())
        records = []
        rounding_edges = (0.1234567895, 1.9999999996, -0.0000000004, 2.0000000005)
        layers = ("edge1", "edge2", "cloud")
        for i in range(200):
            s = rounding_edges[i % len(rounding_edges)] + i * 0.125
            rec = (_task(i % 17, type_key=("qa" if i % 2 else "alarm")),
                   layers[i % len(layers)], s, s + 0.75 + (i % 5) * 0.001)
            out.append(rec)
            records.append(rec)
            self.assertEqual(out.out_count, i + 1)
            self.assertEqual(out.out_digest(),
                             legacy_digest_from_rows(legacy_rows(records)))
            self.assertEqual(len(out), i + 1)
            self.assertAlmostEqual(busy_time(out),
                                   sum(e - s for _, _, s, e in legacy_rows(records)))
        self.assertTrue(out.verify_full())

    def test_T07_empty_single_slice_consumer_semantics(self):
        out = AppendOnlyOut()
        self.assertEqual(list(out), [])
        self.assertEqual(out[0:0], [])
        with self.assertRaises(IndexError):
            _ = out[0]
        rec = (_task(7), "cloud", 1.2345678901234, 2.9999999996)
        out.append(rec)
        self.assertEqual(out.out_digest(), legacy_digest_from_rows(legacy_rows([rec])))
        self.assertEqual(out[0][0].tid, 7)
        self.assertEqual(out[-1][1], "cloud")
        self.assertEqual([r[0].tid for r in out[0:1]], [7])
        with self.assertRaises(TypeError):
            _ = out["a"]
        with self.assertRaises(IndexError):
            _ = out[5]
        with self.assertRaises(TypeError):
            out[0][3] = 999.0
        with self.assertRaises(TypeError):
            out[0:1] = []

    def test_T08_append_atomicity_on_serialization_failure(self):
        out, _ = fresh(3)
        before = (out.out_count, out.out_digest(), busy_time(out))
        with patch("env.json.dumps", side_effect=RuntimeError("serialization failure")):
            with self.assertRaises(RuntimeError):
                out.append((_task(9), "edge1", 5.0, 6.0))
        self.assertEqual((out.out_count, out.out_digest(), busy_time(out)), before)
        self.assertTrue(out.verify_full())
        out.append((_task(9), "edge1", 5.0, 6.0))
        self.assertEqual(out.out_count, 4)
        records = [(_task(i), "edge1", float(i), float(i) + 1.0) for i in range(3)]
        records.append((_task(9), "edge1", 5.0, 6.0))
        self.assertEqual(out.out_digest(), legacy_digest_from_rows(legacy_rows(records)))

    def test_T08_failed_append_type_does_not_change_state(self):
        out, _ = fresh(2)
        before = (out.out_count, out.out_digest())
        for bad in ((1, 2, 3), [_task(1), "edge1", 0, 1], "abcd"):
            with self.assertRaises(TypeError):
                out.append(bad)
        self.assertEqual((out.out_count, out.out_digest()), before)

    def test_T09_iterator_materialized_semantics_and_len_strict(self):
        out, _ = fresh(3)
        # 迭代器在 iter(out) 即校验并物化：之后对象被篡改不影响已返回迭代器
        it = iter(out)
        object.__setattr__(out, "_AppendOnlyOut__anchor", ())
        self.assertEqual(len([r for r in it]), 3)
        # __len__ 与其它入口一致走完整性校验（相对旧实现的有意行为变化）
        with self.assertRaisesRegex(AssertionError, "state anchor tampered"):
            len(out)

    def test_T12_task_tid_mutation_after_append_is_row_snapshot_semantics(self):
        tasks = [_task(10), _task(11), _task(12)]
        out = AppendOnlyOut()
        records = []
        for i, task in enumerate(tasks):
            rec = (task, "edge1", float(i), float(i) + 1.0)
            out.append(rec)
            records.append(rec)
        baseline = legacy_digest_from_rows(legacy_rows(records))
        self.assertEqual(out.out_digest(), baseline)
        # append 后改写活 Task.tid：历史行快照/摘要不变，不产生审计假阳性
        for task in tasks:
            task.tid += 100
        self.assertEqual(out.out_digest(), baseline)
        self.assertEqual(out.out_count, 3)
        self.assertEqual(snapshot_like(out)["out_sha256"], baseline)
        self.assertAlmostEqual(busy_time(out), 3.0)
        self.assertTrue(out.verify_full())
        self.assertEqual([r[0].tid for r in out], [110, 111, 112])


if __name__ == "__main__":
    unittest.main()
