# -*- coding: utf-8 -*-
"""WP5-C1 DEF-PERF-01 设计原型的负向/等价性测试（非受控源码，非验收证据）。

运行：C:/Python314/python.exe test_proto.py
"""
import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from append_only_out_proto import AppendOnlyOut


class DummyTask:
    __slots__ = ("tid",)

    def __init__(self, tid):
        self.tid = tid


def make_task(tid):
    return DummyTask(tid)


def legacy_rows(out):
    return [[int(t.tid), str(layer), round(float(s), 9), round(float(e), 9)]
            for t, layer, s, e in iter(out)]


def legacy_digest(out):
    payload = json.dumps(legacy_rows(out), ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def fresh(n=3):
    out = AppendOnlyOut()
    for i in range(n):
        out.append((make_task(i), "edge1", float(i), float(i) + 1.0))
    return out


def busy_time(out):
    # 与 _Pool.busy_time 相同消费方式：解包迭代，不吞异常
    return sum(e - s for _, _l, s, e in out)


def snapshot_like(out):
    # 与 runner_physical_state_snapshot 相同的每事件读取组合
    return {"out_count": out.out_count, "out_sha256": out.out_digest()}


def build_forged_state(out, replace_middle=True):
    """从可达私有状态构造“中间记录被替换、长度/尾记录/摘要字段照抄”的伪状态。"""
    state = out._AppendOnlyOut__state
    tip, count, hasher, digest_hex, last_row = state
    nodes = []
    node = tip
    while node is not None:
        nodes.append(node[0])
        node = node[2]
    nodes.reverse()
    if replace_middle and len(nodes) >= 3:
        nodes[1] = (make_task(999), "edge2", 0.5, 1.5)
    forged_tip = None
    for i, rec in enumerate(nodes, start=1):
        forged_tip = (rec, i, forged_tip)
    return (forged_tip, count, hasher, digest_hex, last_row)


class TestProtoAppendOnlyOut(unittest.TestCase):
    def test_digest_matches_legacy_many_appends(self):
        out = AppendOnlyOut()
        self.assertEqual(out.out_count, 0)
        self.assertEqual(out.out_digest(), hashlib.sha256(b"[]").hexdigest())
        for i in range(200):
            out.append((make_task(i * 3 % 17), "edge1", i * 0.125,
                        i * 0.125 + 0.75 + (i % 5) * 0.001))
            self.assertEqual(out.out_count, i + 1)
            self.assertEqual(out.out_digest(), legacy_digest(out))
            self.assertEqual(len(out), i + 1)
            self.assertAlmostEqual(busy_time(out), sum(e - s for _, _, s, e in legacy_rows(out)))
        self.assertTrue(out.verify_full())

    def test_empty_and_single_edges(self):
        out = AppendOnlyOut()
        self.assertEqual(list(out), [])
        self.assertEqual(out.out_digest(), hashlib.sha256(b"[]").hexdigest())
        out.append((make_task(7), "cloud", 1.2345678901234, 2.9999999996))
        self.assertEqual(out.out_digest(), legacy_digest(out))
        self.assertEqual(out[0][0].tid, 7)
        self.assertEqual(out[-1][1], "cloud")
        self.assertEqual([r[0].tid for r in out[0:1]], [7])
        with self.assertRaises(IndexError):
            _ = out[5]

    def test_blocks_api_mutation_and_legacy_attr_names(self):
        out = fresh(3)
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
        # 旧探测使用的两个内部 list 名在新结构中不存在，object.__setattr__ 同样阻断
        with self.assertRaises(AttributeError):
            object.__setattr__(out, "_AppendOnlyOut__records", [])
        with self.assertRaises(AttributeError):
            object.__setattr__(out, "_AppendOnlyOut__rows", [])
        # 真实内部存储是三元素不可变 tuple，索引替换在结构上不可能
        with self.assertRaises(TypeError):
            out._AppendOnlyOut__state[0] = None
        with self.assertRaises(TypeError):
            out._AppendOnlyOut__state[0][0] = None
        self.assertEqual(out.out_digest(), before)

    def test_middle_record_whole_state_replacement_blocked(self):
        out = fresh(3)
        before = out.out_digest()
        forged = build_forged_state(out)
        # 单槽替换实际存储：锚点身份不一致，O(1) 阻断
        object.__setattr__(out, "_AppendOnlyOut__state", forged)
        for call in (lambda: out.out_count, out.out_digest, lambda: len(out),
                     lambda: list(out), lambda: out[1], lambda: busy_time(out),
                     lambda: snapshot_like(out), lambda: out.append(
                         (make_task(9), "edge1", 9.0, 10.0))):
            with self.assertRaisesRegex(AssertionError, "state anchor tampered"):
                call()
        # 单槽替换锚点：同样阻断且不影响原状态对象
        out2 = fresh(3)
        object.__setattr__(out2, "_AppendOnlyOut__anchor", forged)
        for call in (lambda: out2.out_count, out2.out_digest, lambda: busy_time(out2)):
            with self.assertRaisesRegex(AssertionError, "state anchor tampered"):
                call()

    def test_copied_metadata_forgery_with_both_slots_caught_by_full_audit(self):
        """同时替换两个槽并照抄摘要：O(1) 无法扫描中间节点，由 verify_full 检出。

        对应设计文档 T3 边界：同进程全量重写私有状态不属于 O(1) 防御范围；
        审计边界 verify_full() 可检出“内容改动但摘要照抄”。
        """
        out = fresh(3)
        forged = build_forged_state(out)
        object.__setattr__(out, "_AppendOnlyOut__state", forged)
        object.__setattr__(out, "_AppendOnlyOut__anchor", forged)
        # 显式记录边界：O(1) 摘要读取仅返回照抄的摘要（文档已声明 T3 不防御）
        self.assertEqual(out.out_digest(), legacy_digest(fresh(3)))
        # 审计级校验发现内容与摘要不一致
        with self.assertRaisesRegex(AssertionError, "content/digest mismatch"):
            out.verify_full()

    def test_record_digest_inconsistency_blocked(self):
        # (a) 原地向已发布 hasher 追加字节
        out = fresh(3)
        out._AppendOnlyOut__state[2].update(b"tamper")
        for call in (lambda: out.out_count, out.out_digest, lambda: len(out),
                     lambda: list(out), lambda: busy_time(out)):
            with self.assertRaisesRegex(AssertionError, "record/digest inconsistent"):
                call()
        # (b) 两个槽同时替换为“摘要字段被改”的自洽形状状态
        out2 = fresh(3)
        st = out2._AppendOnlyOut__state
        bad = (st[0], st[1], st[2], "0" * 64, st[4])
        object.__setattr__(out2, "_AppendOnlyOut__state", bad)
        object.__setattr__(out2, "_AppendOnlyOut__anchor", bad)
        with self.assertRaisesRegex(AssertionError, "record/digest inconsistent"):
            out2.out_digest()
        # (c) 尾记录与 last_row 不一致
        out3 = fresh(3)
        st = out3._AppendOnlyOut__state
        tip, count, hasher, digest_hex, last_row = st
        bad_tip = ((make_task(77), "edge1", 0.0, 999.0), count, tip[2])
        bad_state = (bad_tip, count, hasher, digest_hex, last_row)
        object.__setattr__(out3, "_AppendOnlyOut__state", bad_state)
        object.__setattr__(out3, "_AppendOnlyOut__anchor", bad_state)
        with self.assertRaisesRegex(AssertionError, "history tail tampered"):
            out3.out_digest()
        # (d) 计数/节点序号不一致
        out4 = fresh(3)
        st = out4._AppendOnlyOut__state
        bad_tip = (st[0][0], 2, st[0][2])
        bad_state = (bad_tip, 3, st[2], st[3], st[4])
        object.__setattr__(out4, "_AppendOnlyOut__state", bad_state)
        object.__setattr__(out4, "_AppendOnlyOut__anchor", bad_state)
        with self.assertRaisesRegex(AssertionError, "history length tampered"):
            out4.out_digest()
        # (e) 非法状态类型/长度
        out5 = fresh(1)
        object.__setattr__(out5, "_AppendOnlyOut__state", [])
        object.__setattr__(out5, "_AppendOnlyOut__anchor", out5._AppendOnlyOut__state)
        with self.assertRaisesRegex(AssertionError, "state malformed"):
            out5.out_count

    def test_busy_time_propagates_integrity_failure(self):
        out = fresh(4)
        baseline_busy = busy_time(out)
        self.assertAlmostEqual(baseline_busy, 4.0)
        object.__setattr__(out, "_AppendOnlyOut__anchor", ())
        with self.assertRaises(AssertionError):
            busy_time(out)
        with self.assertRaises(AssertionError):
            snapshot_like(out)

    def test_append_atomic_on_failure(self):
        out = fresh(3)
        before_digest, before_count = out.out_digest(), out.out_count
        real_dumps = json.dumps

        def boom(*a, **k):
            raise RuntimeError("serialization failure")

        with patch("append_only_out_proto.json.dumps", side_effect=boom):
            with self.assertRaises(RuntimeError):
                out.append((make_task(9), "edge1", 5.0, 6.0))
        self.assertEqual(out.out_digest(), before_digest)
        self.assertEqual(out.out_count, before_count)
        self.assertEqual(busy_time(out), 3.0)
        self.assertTrue(out.verify_full())
        # 故障后仍可正常追加（状态未被破坏）
        out.append((make_task(9), "edge1", 5.0, 6.0))
        self.assertEqual(out.out_count, 4)
        self.assertEqual(out.out_digest(), legacy_digest(out))

    def test_failed_append_type_does_not_change_state(self):
        out = fresh(2)
        before = (out.out_count, out.out_digest())
        for bad in ((1, 2, 3), [make_task(1), "edge1", 0, 1], "abcd"):
            with self.assertRaises(TypeError):
                out.append(bad)
        self.assertEqual((out.out_count, out.out_digest()), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
