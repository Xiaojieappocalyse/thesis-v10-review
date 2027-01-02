# -*- coding: utf-8 -*-
"""WP5-C1 DEF-PERF-01 修复设计原型（非受控源码，仅供设计审查可行性验证）。

对应目标提交 aa7fdfe 的受控源码 sim/env.py::AppendOnlyOut。
本文件不修改任何受控源码，不作为验收证据；仅验证：
1. 不可变链式存储 + 单一封存状态（sealed state）能否在 O(1) 校验下阻断
   WP5C 探测到的四类中间记录漏报与摘要不一致；
2. 摘要语义与旧版完整列表规范化 JSON SHA256 逐字节一致；
3. append / out_count / out_digest 的常数开销相对旧实现无明显退化。
"""
import hashlib
import json


class AppendOnlyOut:
    """原型实现：不可变节点链 + 封存状态 + 锚点副本。

    内部状态：
      __state = (tip, count, hasher, digest_hex, last_row)
        tip       : None 或 (record, index, prev_node) 不可变 tuple
        record    : (task, layer, start, end) 不可变 tuple（与旧实现一致）
        index     : 1-based 追加序号，等于追加后 count
        prev_node : 上一节点 tuple 或 None
        hasher    : 已喂入 "[" 与全部行字节的 SHA256 对象；发布后不再原地修改，
                    下一次 append 从副本推进
        digest_hex: 当前历史最终摘要 = copy(hasher).update(b"]").hexdigest()
        last_row  : 末条规范化行 tuple 或 None
      __anchor = 与 __state 同一 tuple 对象；单槽替换可被 O(1) 身份校验发现

    边界声明（必须写入设计文档）：
      - 普通属性赋值、索引/切片赋值、clear/pop/extend 等在结构上不可用；
      - 内部无任何可变 list/dict/bytearray；节点链与状态元组全部不可变；
      - 通过可达引用篡改单个内部槽、原地修改 hasher、构造摘要不一致状态，
        均被 _assert_intact() 以 AssertionError 阻断；
      - 同进程拥有完整写权限的代码若同时重写 __state 与 __anchor 并重算全部
        摘要，可在 O(1) 下构造自洽的伪状态。这属于任意代码执行边界，
        纯 Python 进程内无法防御；由 verify_full()（O(N)，审计边界调用）
        或进程隔离负责，不得宣称绝对不可篡改。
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

    # ---------- 内部：完整性校验与行规范化 ----------

    @staticmethod
    def _row_of(record):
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
        if count == 0:
            if tip is not None or last_row is not None:
                raise AssertionError("AppendOnlyOut empty state tampered")
        else:
            if type(tip) is not tuple or len(tip) != 3:
                raise AssertionError("AppendOnlyOut history node malformed")
            if tip[1] != count:
                raise AssertionError("AppendOnlyOut history length tampered")
            record = tip[0]
            if type(record) is not tuple or len(record) != 4:
                raise AssertionError("AppendOnlyOut history record malformed")
            try:
                tail = self._row_of(record)
            except Exception as exc:
                raise AssertionError("AppendOnlyOut history tail tampered") from exc
            if tail != last_row:
                raise AssertionError("AppendOnlyOut history tail tampered")
        try:
            actual = self._finalize(hasher)
        except Exception as exc:
            raise AssertionError("AppendOnlyOut digest state malformed") from exc
        if actual != digest_hex:
            raise AssertionError("AppendOnlyOut record/digest inconsistent")
        return state

    def _materialize(self):
        state = self._assert_intact()
        tip = state[0]
        records = []
        node = tip
        while node is not None:
            records.append(node[0])
            node = node[2]
        records.reverse()
        return records

    # ---------- 写入：单次发布 ----------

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
        new_tip = (record, count + 1, prev_tip)
        new_state = (new_tip, count + 1, new_hasher, new_digest, row)

        object.__setattr__(self, "_AppendOnlyOut__state", new_state)
        object.__setattr__(self, "_AppendOnlyOut__anchor", new_state)

    # ---------- 公共读取接口：统一走 _assert_intact ----------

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
        records = self._materialize()
        return records[idx]

    # ---------- 审计级完整校验（O(N)，不在事件热路径调用） ----------

    def verify_full(self):
        state = self._assert_intact()
        tip, count, hasher, digest_hex, last_row = state
        records = self._materialize()
        if len(records) != count:
            raise AssertionError("AppendOnlyOut history length tampered")
        rows = [self._row_of(rec) for rec in records]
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
