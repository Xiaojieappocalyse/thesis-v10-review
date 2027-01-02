# -*- coding: utf-8 -*-
"""WP5-C1 设计原型 v2 的完整入口矩阵与新增边界测试（非受控源码，非验收证据）。

覆盖独立审查要求的补充项：
- 链遍历终止性：断链、节点序号错乱、超长链（步数上限）；
- Task.tid 生命周期：append 后改写 task.tid 不产生摘要/审计假阳性；
- T-02/T-05/T-06 全入口矩阵（含 iter(out) 调用本身、append、verify_full）。

运行：C:/Python314/python.exe test_proto_v2.py
"""
import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from append_only_out_proto_v2 import AppendOnlyOut


class DummyTask:
    __slots__ = ("tid",)

    def __init__(self, tid):
        self.tid = tid


def make_task(tid):
    return DummyTask(tid)


def legacy_rows(records):
    return [[int(t.tid), str(layer), round(float(s), 9), round(float(e), 9)]
            for t, layer, s, e in records]


def legacy_digest_from_rows(rows):
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def fresh(n=3):
    out = AppendOnlyOut()
    records = []
    for i in range(n):
        rec = (make_task(i), "edge1", float(i), float(i) + 1.0)
        out.append(rec)
        records.append(rec)
    return out, records


def busy_time(out):
    return sum(e - s for _, _l, s, e in out)


def snapshot_like(out):
    return {"out_count": out.out_count, "out_sha256": out.out_digest()}


ENTRY_FUNCS = {
    "iter_call": lambda o: iter(o),
    "out_count": lambda o: o.out_count,
    "out_digest": lambda o: o.out_digest(),
    "len": lambda o: len(o),
    "list": lambda o: list(o),
    "getitem_1": lambda o: o[1],
    "getitem_neg1": lambda o: o[-1],
    "getitem_slice": lambda o: o[0:2],
    "busy_time": lambda o: busy_time(o),
    "snapshot_like": lambda o: snapshot_like(o),
    "append": lambda o: o.append((make_task(999), "edge2", 99.0, 100.0)),
    "verify_full": lambda o: o.verify_full(),
}


def state_of(out):
    return out._AppendOnlyOut__state


def set_both_slots(out, state):
    object.__setattr__(out, "_AppendOnlyOut__state", state)
    object.__setattr__(out, "_AppendOnlyOut__anchor", state)


def chain_from_nodes(tip):
    nodes = []
    node = tip
    while node is not None:
        nodes.append(node)
        node = node[3]
    nodes.reverse()
    return nodes


def link_pairs(pairs):
    """pairs: list of (record, row) oldest->newest -> tip node with indexes 1..n."""
    node = None
    for idx, (record, row) in enumerate(pairs, start=1):
        node = (record, row, idx, node)
    return node


class TestProtoV2(unittest.TestCase):
    # ---------- 正向：摘要/消费者语义 ----------

    def test_digest_matches_legacy_many_appends(self):
        out = AppendOnlyOut()
        self.assertEqual(out.out_count, 0)
        self.assertEqual(out.out_digest(), hashlib.sha256(b"[]").hexdigest())
        self.assertTrue(out.verify_full())
        records = []
        for i in range(200):
            rec = (make_task(i * 3 % 17), "edge1", i * 0.125,
                   i * 0.125 + 0.75 + (i % 5) * 0.001)
            out.append(rec)
            records.append(rec)
            self.assertEqual(out.out_count, i + 1)
            self.assertEqual(out.out_digest(), legacy_digest_from_rows(legacy_rows(records)))
            self.assertEqual(len(out), i + 1)
            self.assertAlmostEqual(busy_time(out),
                                   sum(e - s for _, _, s, e in legacy_rows(records)))
        self.assertTrue(out.verify_full())

    def test_empty_single_slice_edges(self):
        out = AppendOnlyOut()
        self.assertEqual(list(out), [])
        self.assertEqual(out[0:0], [])
        self.assertEqual(out.out_digest(), hashlib.sha256(b"[]").hexdigest())
        with self.assertRaises(IndexError):
            _ = out[0]
        rec = (make_task(7), "cloud", 1.2345678901234, 2.9999999996)
        out.append(rec)
        self.assertEqual(out.out_digest(),
                         legacy_digest_from_rows(legacy_rows([rec])))
        self.assertEqual(out[0][0].tid, 7)
        self.assertEqual(out[-1][1], "cloud")
        self.assertEqual([r[0].tid for r in out[0:1]], [7])
        with self.assertRaises(TypeError):
            _ = out["a"]
        with self.assertRaises(IndexError):
            _ = out[5]

    def test_blocks_api_mutation_and_legacy_attr_names(self):
        out, _records = fresh(3)
        before = out.out_digest()
        with self.assertRaises(TypeError):
            out[0][3] = 999.0
        with self.assertRaises(TypeError):
            out[0:1] = []
        with self.assertRaises(TypeError):
            out.append([make_task(9), "edge1", 0.0, 1.0])
        for name in ("_records", "_rows", "_count", "out_count", "anything"):
            with self.subTest(name=name), self.assertRaises(AttributeError):
                setattr(out, name, [])
        for forbidden in ("clear", "pop", "remove", "extend", "__setitem__"):
            self.assertFalse(hasattr(out, forbidden))
        with self.assertRaises(AttributeError):
            object.__setattr__(out, "_AppendOnlyOut__records", [])
        with self.assertRaises(AttributeError):
            object.__setattr__(out, "_AppendOnlyOut__rows", [])
        with self.assertRaises(TypeError):
            state_of(out)[0] = None
        self.assertEqual(out.out_digest(), before)

    # ---------- 全入口矩阵 ----------

    def _assert_all_entries_blocked(self, make_tampered, regex, tag):
        for label, func in ENTRY_FUNCS.items():
            with self.subTest(tag=tag, entry=label):
                out = make_tampered()
                with self.assertRaisesRegex(AssertionError, regex, msg=f"{tag}/{label}"):
                    func(out)

    def test_entry_matrix_single_slot_replacement(self):
        def make():
            out, _ = fresh(3)
            st = state_of(out)
            # 替换为另一等价内容但不同对象身份的状态
            object.__setattr__(out, "_AppendOnlyOut__state",
                               (st[0], st[1], st[2].copy(), st[3], st[4]))
            return out

        self._assert_all_entries_blocked(make, "state anchor tampered", "single_slot")

    def test_entry_matrix_hasher_injected(self):
        def make():
            out, _ = fresh(3)
            state_of(out)[2].update(b"tamper")
            return out

        self._assert_all_entries_blocked(make, "record/digest inconsistent", "hasher")

    def test_entry_matrix_digest_field_mismatch(self):
        def make():
            out, _ = fresh(3)
            st = state_of(out)
            set_both_slots(out, (st[0], st[1], st[2], "0" * 64, st[4]))
            return out

        self._assert_all_entries_blocked(make, "record/digest inconsistent", "digest")

    def test_entry_matrix_tail_row_mismatch(self):
        def make():
            out, _ = fresh(3)
            st = state_of(out)
            tip = st[0]
            fake_row = (999, "edge2", 0.5, 1.5)
            bad_tip = (tip[0], fake_row, tip[2], tip[3])
            set_both_slots(out, (bad_tip, st[1], st[2], st[3], st[4]))
            return out

        self._assert_all_entries_blocked(make, "history tail tampered", "tail_row")

    def test_entry_matrix_record_row_mismatch(self):
        def make():
            out, _ = fresh(3)
            st = state_of(out)
            tip = st[0]
            rec = tip[0]
            bad_record = (rec[0], rec[1], rec[2], 999.0)
            bad_tip = (bad_record, tip[1], tip[2], tip[3])
            set_both_slots(out, (bad_tip, st[1], st[2], st[3], st[4]))
            return out

        self._assert_all_entries_blocked(make, "history record/row inconsistent",
                                         "record_row")

    def test_entry_matrix_count_index_mismatch(self):
        def make_idx():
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

        self._assert_all_entries_blocked(make_idx, "history length tampered", "tip_index")
        self._assert_all_entries_blocked(make_count, "history length tampered", "count_mismatch")
        self._assert_all_entries_blocked(make_negative, "history count tampered", "count_negative")

    def test_entry_matrix_state_shape_and_count_type(self):
        def make_list():
            out, _ = fresh(3)
            bad = []
            set_both_slots(out, bad)
            return out

        def make_len4():
            out, _ = fresh(3)
            st = state_of(out)
            set_both_slots(out, (st[0], st[1], st[2], st[3]))
            return out

        def make_bool_count():
            out, _ = fresh(3)
            st = state_of(out)
            set_both_slots(out, (st[0], True, st[2], st[3], st[4]))
            return out

        def make_empty_bad():
            out = AppendOnlyOut()
            st = state_of(out)
            set_both_slots(out, ((make_task(0), "edge1", 0.0, 1.0) and
                                 ((make_task(0), "edge1", 0.0, 1.0),
                                  (0, "edge1", 0.0, 1.0), 0, None),
                                 0, st[2], st[3], (0, "edge1", 0.0, 1.0)))
            return out

        def make_bad_row_type():
            out, _ = fresh(3)
            st = state_of(out)
            tip = st[0]
            bad_row = ("not_int", "edge1", 0.0, 1.0)
            bad_tip = (tip[0], bad_row, tip[2], tip[3])
            set_both_slots(out, (bad_tip, st[1], st[2], st[3], bad_row))
            return out

        self._assert_all_entries_blocked(make_list, "state malformed", "state_list")
        self._assert_all_entries_blocked(make_len4, "state malformed", "state_len4")
        self._assert_all_entries_blocked(make_bool_count, "history count tampered", "count_bool")
        self._assert_all_entries_blocked(make_empty_bad, "empty state tampered", "empty_bad")
        self._assert_all_entries_blocked(make_bad_row_type, "history row malformed", "row_type")

    def test_busy_time_and_snapshot_blocked_for_three_tamper_classes(self):
        def by_anchor():
            out, _ = fresh(4)
            object.__setattr__(out, "_AppendOnlyOut__anchor", ())
            return out

        def by_hasher():
            out, _ = fresh(4)
            state_of(out)[2].update(b"x")
            return out

        def by_tail():
            out, _ = fresh(4)
            st = state_of(out)
            tip = st[0]
            # 改尾行但保持 record/last_row：令 row 与 last_row 不一致
            bad_tip = (tip[0], (77, "edge1", 0.0, 1.0), tip[2], tip[3])
            set_both_slots(out, (bad_tip, st[1], st[2], st[3], st[4]))
            return out

        for maker, regex in ((by_anchor, "state anchor tampered"),
                             (by_hasher, "record/digest inconsistent"),
                             (by_tail, "history tail tampered")):
            for name, fn in (("busy_time", busy_time), ("snapshot_like", snapshot_like)):
                with self.subTest(case=regex, entry=name):
                    out = maker()
                    with self.assertRaisesRegex(AssertionError, regex):
                        fn(out)

    # ---------- Task.tid 生命周期 ----------

    def test_task_tid_mutation_after_append_is_not_integrity_failure(self):
        tasks = [make_task(10), make_task(11), make_task(12)]
        out = AppendOnlyOut()
        records = []
        for i, task in enumerate(tasks):
            rec = (task, "edge1", float(i), float(i) + 1.0)
            out.append(rec)
            records.append(rec)
        baseline_digest = legacy_digest_from_rows(legacy_rows(records))
        self.assertEqual(out.out_digest(), baseline_digest)
        # 追加后改写全部 Task.tid（活对象变化，不是账本存储变化）
        for task in tasks:
            task.tid += 100
        self.assertEqual(out.out_digest(), baseline_digest)
        self.assertEqual(out.out_count, 3)
        self.assertEqual(len(out), 3)
        self.assertEqual([r[0].tid for r in out], [110, 111, 112])
        self.assertAlmostEqual(busy_time(out), 3.0)
        self.assertTrue(out.verify_full())
        self.assertEqual(out.out_digest(), baseline_digest)
        self.assertEqual(snapshot_like(out)["out_sha256"], baseline_digest)

    # ---------- 遍历终止性与结构校验 ----------

    def test_chain_traversal_broken_chain(self):
        out, _ = fresh(3)
        st = state_of(out)
        tip = st[0]
        broken_tip = (tip[0], tip[1], tip[2], None)  # 声称 3 条，实际只 1 条
        set_both_slots(out, (broken_tip, st[1], st[2], st[3], st[4]))
        # O(1) 入口只验证 tip，不断链；全链 / 审计入口必须失败并终止
        self.assertEqual(out.out_count, 3)
        for fn, regex in ((lambda: iter(out), "history length tampered"),
                          (lambda: list(out), "history length tampered"),
                          (lambda: out[0], "history length tampered"),
                          (lambda: out.verify_full(), "history length tampered"),
                          (lambda: busy_time(out), "history length tampered")):
            with self.assertRaisesRegex(AssertionError, regex):
                fn()

    def test_chain_traversal_node_index_disorder(self):
        out, _ = fresh(3)
        st = state_of(out)
        nodes = chain_from_nodes(st[0])  # oldest -> newest, len 3
        rec0, row0 = nodes[0][0], nodes[0][1]
        rec1, row1 = nodes[1][0], nodes[1][1]
        rec2, row2 = nodes[2][0], nodes[2][1]
        n0 = (rec0, row0, 1, None)
        n1_bad = (rec1, row1, 1, n0)  # 应为 index=2
        tip = (rec2, row2, 3, n1_bad)
        set_both_slots(out, (tip, 3, st[2], st[3], row2))
        with self.assertRaisesRegex(AssertionError, "history node index tampered"):
            list(out)
        with self.assertRaisesRegex(AssertionError, "history node index tampered"):
            out.verify_full()

    def test_chain_traversal_overlength_step_cap(self):
        out, _ = fresh(3)
        st = state_of(out)
        nodes = chain_from_nodes(st[0])
        rec0, row0 = nodes[0][0], nodes[0][1]
        rec1, row1 = nodes[1][0], nodes[1][1]
        rec2, row2 = nodes[2][0], nodes[2][1]
        n0 = (rec0, row0, 1, None)
        n1 = (rec1, row1, 1, n0)  # 挂第三个节点的隐藏尾巴
        tip = (rec2, row2, 2, n1)  # state count=2，tip index=2
        set_both_slots(out, (tip, 2, st[2], st[3], row2))
        self.assertEqual(out.out_count, 2)  # O(1) 只看 tip 可暂时通过
        with self.assertRaisesRegex(AssertionError, "cycle or length tampered"):
            list(out)
        with self.assertRaisesRegex(AssertionError, "cycle or length tampered"):
            out.verify_full()

    def test_chain_traversal_malformed_prev(self):
        out, _ = fresh(3)
        st = state_of(out)
        tip = st[0]
        bad_tip = (tip[0], tip[1], tip[2], [])  # prev 非 tuple
        set_both_slots(out, (bad_tip, st[1], st[2], st[3], st[4]))
        with self.assertRaisesRegex(AssertionError, "history node malformed"):
            list(out)
        with self.assertRaisesRegex(AssertionError, "history node malformed"):
            out.verify_full()

    # ---------- T3 边界与 verify_full ----------

    def test_copied_metadata_forgery_caught_by_verify_full(self):
        out, records = fresh(3)
        st = state_of(out)
        nodes = chain_from_nodes(st[0])
        recs_rows = [(n[0], n[1]) for n in nodes]
        # 中间记录与行一致伪造，照抄原摘要/计数/尾
        forged_pairs = list(recs_rows)
        forged_rec = (make_task(999), "edge2", 0.5, 1.5)
        forged_row = (999, "edge2", 0.5, 1.5)
        forged_pairs[1] = (forged_rec, forged_row)
        forged_tip = link_pairs(forged_pairs)
        set_both_slots(out, (forged_tip, st[1], st[2], st[3], st[4]))
        # O(1) 摘要读取照抄摘要（T3 声明：不解锁中间内容）
        self.assertEqual(out.out_digest(), st[3])
        with self.assertRaisesRegex(AssertionError, "content/digest mismatch"):
            out.verify_full()
        # 该伪链 record/row 自身一致，只有 verify_full 重算行摘要能发现内容/摘要不一致；
        # 若只改 record 而不改 stored row，则全链遍历（iter/list）即须阻断。
        out2, _ = fresh(3)
        st2 = state_of(out2)
        nodes2 = chain_from_nodes(st2[0])
        pairs2 = [(n[0], n[1]) for n in nodes2]
        pairs2[1] = (forged_rec, pairs2[1][1])  # record 改、row 照旧
        tip2 = link_pairs(pairs2)
        set_both_slots(out2, (tip2, st2[1], st2[2], st2[3], st2[4]))
        with self.assertRaisesRegex(AssertionError, "history record/row inconsistent"):
            list(out2)
        with self.assertRaisesRegex(AssertionError, "history record/row inconsistent"):
            out2.verify_full()

    def test_append_atomicity_on_serialization_failure(self):
        out, _ = fresh(3)
        before = (out.out_count, out.out_digest(), busy_time(out))
        with patch("append_only_out_proto_v2.json.dumps",
                   side_effect=RuntimeError("serialization failure")):
            with self.assertRaises(RuntimeError):
                out.append((make_task(9), "edge1", 5.0, 6.0))
        self.assertEqual((out.out_count, out.out_digest(), busy_time(out)), before)
        self.assertTrue(out.verify_full())
        out.append((make_task(9), "edge1", 5.0, 6.0))
        self.assertEqual(out.out_count, 4)
        records = [(make_task(i), "edge1", float(i), float(i) + 1.0) for i in range(3)]
        records.append((make_task(9), "edge1", 5.0, 6.0))
        self.assertEqual(out.out_digest(), legacy_digest_from_rows(legacy_rows(records)))

    def test_failed_append_type_does_not_change_state(self):
        out, _ = fresh(2)
        before = (out.out_count, out.out_digest())
        for bad in ((1, 2, 3), [make_task(1), "edge1", 0, 1], "abcd"):
            with self.assertRaises(TypeError):
                out.append(bad)
        self.assertEqual((out.out_count, out.out_digest()), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
