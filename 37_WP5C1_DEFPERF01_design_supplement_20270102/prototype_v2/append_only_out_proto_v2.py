# -*- coding: utf-8 -*-
"""WP5-C1 DEF-PERF-01 修复设计原型 v2（非受控源码，仅设计补充审查用）。

回应独立审查三项补充条件：
1. 链遍历有界：步数不得超过 count；节点序号必须递减匹配；断链/超长链/循环均抛 AssertionError。
2. 历史行语义：每个节点保存 append 时的规范化行快照（等价旧 __rows 的不可变版本），
   完整性校验不再读取活 Task.tid；避免 Task.tid 后续变化造成审计假阳性。
3. 入口矩阵：所有读取/迭代/摘要/追加入口统一 _assert_intact()；完整矩阵由 test_proto_v2.py 覆盖。

非受控源码，不作为验收证据。
"""
import hashlib
import json


class AppendOnlyOut:
    """不可变节点链 + 每节点行快照 + 封存状态 + 锚点副本。

    __state = (tip, count, hasher, digest_hex, last_row)
      tip       : None 或 (record, row, index, prev_node)，节点 tuple 长度 4
                  record=(task, layer, start, end)（与旧实现消费者返回一致）
                  row=(tid, layer, round(start,9), round(end,9)) 追加时快照
                  index=1..count（1-based 追加序号）
                  prev_node=上一节点或 None
      __anchor  : 与 __state 同一 tuple 对象，用于 O(1) 发现单槽替换

    完整性校验域：以追加时快照的规范化 row 为准；append 之后不再读取活 Task.tid。
    普通属性赋值、索引/切片赋值、clear/pop/extend 结构上不可用。
    T3 边界（同进程任意代码同步重写两槽并重算全部元数据）纯 Python 不可防，
    由 verify_full()（O(N)，审计边界）检出摘要照抄型伪造或进程隔离处理。
    """
    __slots__ = ("__state", "__anchor")

    def __init__(self):
        hasher = hashlib.sha256(b"[")
        d = hasher.copy()
        d.update(b"]")
        state = (None, 0, hasher, d.hexdigest(), None)
        object.__setattr__(self, "_AppendOnlyOut__state", state)
        object.__setattr__(self, "_AppendOnlyOut__anchor", state)

    def __setattr__(self, name, value):
        raise AttributeError("AppendOnlyOut is append-only; attribute assignment is forbidden")

    # ---------- 规范化与形状校验（不读取活 Task 对象属性） ----------

    @staticmethod
    def _row_of(record):
        """仅 append 时调用：从记录参数生成追加时行快照。"""
        return (int(record[0].tid), str(record[1]),
                round(float(record[2]), 9), round(float(record[3]), 9))

    @staticmethod
    def _row_bytes(row):
        return json.dumps(list(row), ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), default=str).encode("utf-8")

    @staticmethod
    def _finalize(hasher):
        h = hasher.copy()
        h.update(b"]")
        return h.hexdigest()

    @staticmethod
    def _valid_row(row):
        return (type(row) is tuple and len(row) == 4
                and type(row[0]) is int
                and type(row[1]) is str
                and type(row[2]) is float
                and type(row[3]) is float)

    @staticmethod
    def _record_matches_row(record, row):
        """只比较 append 时固化的字段；不读取 record[0].tid（活 Task 属性）。"""
        if type(record) is not tuple or len(record) != 4:
            return False
        try:
            return (str(record[1]) == row[1]
                    and round(float(record[2]), 9) == row[2]
                    and round(float(record[3]), 9) == row[3])
        except Exception:
            return False

    def _assert_tip(self, state):
        """单个 tip 节点的 O(1) 形状/行/记录一致性校验。"""
        tip, count, _h, _d, last_row = state
        if count == 0:
            if tip is not None or last_row is not None:
                raise AssertionError("AppendOnlyOut empty state tampered")
            return
        if type(tip) is not tuple or len(tip) != 4:
            raise AssertionError("AppendOnlyOut history node malformed")
        record, row, index, _prev = tip
        if type(index) is not int or index != count:
            raise AssertionError("AppendOnlyOut history length tampered")
        if not self._valid_row(row):
            raise AssertionError("AppendOnlyOut history row malformed")
        if row != last_row:
            raise AssertionError("AppendOnlyOut history tail tampered")
        if not self._record_matches_row(record, row):
            raise AssertionError("AppendOnlyOut history record/row inconsistent")

    def _assert_intact(self):
        """所有读取/迭代/摘要/追加入口共享的 O(1) 封存校验边界。"""
        state = self.__state
        if state is not self.__anchor:
            raise AssertionError("AppendOnlyOut state anchor tampered")
        if type(state) is not tuple or len(state) != 5:
            raise AssertionError("AppendOnlyOut state malformed")
        tip, count, hasher, digest_hex, last_row = state
        if type(count) is not int or count < 0:
            raise AssertionError("AppendOnlyOut history count tampered")
        self._assert_tip(state)
        try:
            actual = self._finalize(hasher)
        except Exception as exc:
            raise AssertionError("AppendOnlyOut digest state malformed") from exc
        if actual != digest_hex:
            raise AssertionError("AppendOnlyOut record/digest inconsistent")
        return state

    def _walk_nodes(self, state):
        """有界遍历全链：步数≤count，index 必须从 count 递减到 1。"""
        tip, count, _h, _d, _last = state
        records = []
        rows = []
        node = tip
        steps = 0
        expected = count
        while node is not None:
            if steps >= count:
                raise AssertionError("AppendOnlyOut history cycle or length tampered")
            if type(node) is not tuple or len(node) != 4:
                raise AssertionError("AppendOnlyOut history node malformed")
            record, row, index, prev = node
            if type(index) is not int or index != expected:
                raise AssertionError("AppendOnlyOut history node index tampered")
            if not self._valid_row(row):
                raise AssertionError("AppendOnlyOut history row malformed")
            if not self._record_matches_row(record, row):
                raise AssertionError("AppendOnlyOut history record/row inconsistent")
            records.append(record)
            rows.append(row)
            node = prev
            steps += 1
            expected -= 1
        if steps != count or expected != 0:
            raise AssertionError("AppendOnlyOut history length tampered")
        records.reverse()
        rows.reverse()
        return records, rows

    def _materialize(self):
        state = self._assert_intact()
        records, _rows = self._walk_nodes(state)
        return records

    # ---------- 写入：局部构造 + 单次发布 ----------

    def append(self, rec):
        if not isinstance(rec, tuple) or len(rec) != 4:
            raise TypeError("AppendOnlyOut.append expects (task, layer, start, end) tuple")
        state = self._assert_intact()
        task, layer, start, end = rec
        record = (task, str(layer), float(start), float(end))
        row = self._row_of(record)
        row_bytes = self._row_bytes(row)

        prev_tip, count, old_hasher, _digest_hex, _last_row = state
        new_hasher = old_hasher.copy()
        if count:
            new_hasher.update(b",")
        new_hasher.update(row_bytes)
        new_digest = self._finalize(new_hasher)
        new_tip = (record, row, count + 1, prev_tip)
        new_state = (new_tip, count + 1, new_hasher, new_digest, row)

        object.__setattr__(self, "_AppendOnlyOut__state", new_state)
        object.__setattr__(self, "_AppendOnlyOut__anchor", new_state)

    # ---------- 公共接口：统一走 _assert_intact ----------

    @property
    def out_count(self) -> int:
        return self._assert_intact()[1]

    def out_digest(self) -> str:
        return self._assert_intact()[3]

    def __len__(self):
        return self._assert_intact()[1]

    def __iter__(self):
        return iter(self._materialize())

    def __getitem__(self, idx):
        return self._materialize()[idx]

    # ---------- 审计级完整校验（O(N)，不在事件热路径调用） ----------

    def verify_full(self):
        state = self._assert_intact()
        _tip, count, hasher, digest_hex, last_row = state
        records, rows = self._walk_nodes(state)
        if len(rows) != count or len(records) != count:
            raise AssertionError("AppendOnlyOut history length tampered")
        if count and rows[-1] != last_row:
            raise AssertionError("AppendOnlyOut history tail tampered")
        h = hashlib.sha256(b"[")
        for i, row in enumerate(rows):
            if i:
                h.update(b",")
            h.update(self._row_bytes(row))
        recomputed = self._finalize(h)
        if recomputed != digest_hex or recomputed != self._finalize(hasher):
            raise AssertionError("AppendOnlyOut history content/digest mismatch")
        return True
