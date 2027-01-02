# -*- coding: utf-8 -*-
"""端边云事件驱动仿真 v3（多边缘）。

时延结构（对应论文第 3 章）：
  端到端 = 上行传输（×任务到该边缘的距离因子）+ 排队 + 服务（prefill + 输出token×并发下单token时延）
  边缘：M 个节点，各自 K 槽位；并发数越高单 token 越慢（查表）。
  云端：多槽位 + 双程 WAN RTT + 输出长度 ×1.2。
  本地：仅轻量规则（固定延迟，无需槽位）。
"""
import hashlib
import heapq
import json
import config as C
from generator import Task
from obs_view import PoolFeat, feat_from_pool


def transmit_time(task: Task, layer: str = "edge1") -> float:
    """上行传输时间。edge1/edge2 按任务距离因子折算；local/cloud 用基础值。"""
    base = task.data_bytes * 8 / C.R_UP_BPS
    if layer == "edge1":
        return base * task.tf1
    if layer == "edge2":
        return base * task.tf2
    return base


def service_time(task: Task, layer: str, active: int) -> float:
    """active = 本任务开始时的并发任务数（含自身）。"""
    if layer == "local":
        return C.LOCAL_RULE_LATENCY
    tx = transmit_time(task, layer)
    if layer in ("edge1", "edge2"):
        table = C.EDGE_DECODE_TABLE[layer]
        key = min(table, key=lambda k: abs(k - active))
        return tx + task.input_tokens / C.EDGE_PREFILL_TPS[layer] + task.output_tokens * table[key]
    table = C.cloud_decode_table(task.type_key)
    key = min(table, key=lambda k: abs(k - active))
    return (tx + 2 * C.WAN_RTT + getattr(task, "cloud_net", 1.0)
            + task.input_tokens / C.cloud_prefill_tps(task.type_key)
            + task.output_tokens * C.CLOUD_OUTPUT_MULT * table[key])


def energy_use(task: Task, layer: str, svc: float) -> float:
    """任务能耗（焦耳）：终端发射 + 该层计算。"""
    if layer == "local":
        return C.P_LOCAL * svc
    tx = transmit_time(task, layer)
    if layer == "cloud":
        # 能耗只计计算时段（网络等待不计入云端功率）
        compute = svc - tx - 2 * C.WAN_RTT - getattr(task, "cloud_net", 1.0)
        return C.P_TX * tx + C.P_CLOUD * max(compute, 0.0)
    return C.P_TX * tx + C.P_EDGE[layer] * (svc - tx)


class AppendOnlyOut:
    """仅追加完成记录，维护与规范化 JSON SHA256 等价的流式摘要（DEF-PERF-01 v2）。

    结构（WP5-C1 批准设计）：
    - __slots__ 仅 __state/__anchor；无 __dict__；旧 __records/__rows list 彻底移除；
    - 不可变节点链：node = (record, row, index, prev_node)，节点/record/row 均为 tuple；
      row 为 append 时规范化行快照（等价旧 __rows 的历史快照语义）；
    - 封存状态 state = (tip, count, hasher, digest_hex, last_row)，单 tuple 发布；
      __anchor 与 __state 同一对象，用于 O(1) 发现单槽替换；
    - append() 局部补齐新节点/新 hasher 副本/新摘要后一次发布；失败不改变已发布状态；
    - 所有读取/迭代/摘要/追加均先经 _assert_intact() 的 O(1) 封存校验；
    - __iter__ 非生成器：调用即校验并物化；__getitem__ 按旧 list 语义但物化 O(N)。

    完整性边界（写入 A5 注释前必须保留）：
    - T1 普通接口误用结构性阻断；
    - T2 单点私有状态篡改 O(1) 阻断；
    - T3 同进程任意代码同时重写两槽并自洽重算全部元数据不在 O(1) 防御范围，
      由审计级 verify_full()（O(N)）检出摘要照抄/结构不一致，或进程隔离承担；
    - 不宣称“完全不可篡改”；append 后完整性校验不读取活 Task.tid。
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

    # ---------- 规范化与形状校验（完整性校验不读取活 Task 属性） ----------

    @staticmethod
    def _row_of(record):
        """仅 append 时调用：按旧实现口径生成追加时行快照。"""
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

    def _walk_nodes(self, state, collect_rows=False):
        """有界遍历全链：步数<=count，index 必须从 count 递减到 1。

        普通迭代只需要 records，不构造临时 rows 列表；仅 verify_full 需要重算摘要时
        才 collect_rows=True 同时收集行快照。
        """
        tip, count, _h, _d, _last = state
        records = []
        rows = [] if collect_rows else None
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
            if collect_rows:
                rows.append(row)
            node = prev
            steps += 1
            expected -= 1
        if steps != count or expected != 0:
            raise AssertionError("AppendOnlyOut history length tampered")
        records.reverse()
        if collect_rows:
            rows.reverse()
        return records, rows

    def _materialize(self):
        state = self._assert_intact()
        records, _rows = self._walk_nodes(state, collect_rows=False)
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

    # ---------- 审计级完整校验（O(N)，仅测试/独立审计调用） ----------

    def verify_full(self):
        state = self._assert_intact()
        _tip, count, hasher, digest_hex, last_row = state
        records, rows = self._walk_nodes(state, collect_rows=True)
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


class _Pool:
    def __init__(self, slots: int, layer: str):
        if int(slots) <= 0:
            raise ValueError(f"total_slots must be >= 1 for pool {layer!r}, got {slots!r}")
        self.slots = int(slots)
        self.layer = layer
        self.busy = []      # heap: (end, tid, task)
        self.pending = []   # 排队任务
        self.out = AppendOnlyOut()  # (task, layer, start, end)，仅追加 + 流式摘要

    def busy_count(self) -> int:
        """当前实际占用槽位数（整数，0..total_slots）。"""
        return len(self.busy)

    def busy_frac(self) -> float:
        """占用比例 = busy_count / total_slots（仅完美视图）。"""
        return self.busy_count() / self.slots

    def busy_n(self) -> int:
        """兼容旧调用：完美池上等价 busy_count；受限视图不再提供此方法。"""
        return self.busy_count()

    def pending_count(self) -> int:
        return len(self.pending)

    def load_estimate(self) -> float:
        """完美视图的负载估计 = busy_count + pending_count（整数计数相加）。"""
        return float(self.busy_count() + self.pending_count())

    def next_completion(self) -> float:
        return self.busy[0][0] if self.busy else float("inf")

    def pending_n(self) -> float:
        return float(self.pending_count())

    def feat(self, now: float) -> PoolFeat:
        return feat_from_pool(self, now)

    def drain(self, t: float):
        while self.busy and self.busy[0][0] <= t:
            heapq.heappop(self.busy)

    def _start(self, task: Task, t: float):
        svc = service_time(task, self.layer, self.busy_count() + 1)
        end = t + svc
        heapq.heappush(self.busy, (end, task.tid, task))
        self.out.append((task, self.layer, t, end))

    def offer(self, task: Task, t: float, order: str):
        if self.busy_count() < self.slots:
            self._start(task, t)
        else:
            self.pending.append(task)
            self._sort(order)

    def _sort(self, order: str):
        if order == "edf":
            self.pending.sort(key=lambda x: (x.deadline, x.arrival, x.tid))
        else:
            self.pending.sort(key=lambda x: (x.arrival, x.tid))

    def dispatch(self, t: float, order: str):
        while self.pending and self.busy_count() < self.slots:
            task = self.pending.pop(0)
            self._start(task, t)

    def busy_time(self) -> float:
        return sum(e - s for _, _l, s, e in self.out)


class _PendingProxy:
    def __init__(self, n):
        self._n = max(0, int(round(n)))

    def __len__(self):
        return self._n


class _PoolView:
    """对 _Pool 的延迟/噪声视图（A1.1）：只暴露决策者可见信息。

    受限视图不提供真实 busy_count；只能使用可见的 busy_frac 与 pending。
    load_estimate() 是策略侧的可见估计，不是真实整数计数。
    """

    def __init__(self, pool, feat: PoolFeat, now: float):
        if int(pool.slots) <= 0:
            raise ValueError(f"total_slots must be >= 1 for pool {pool.layer!r}")
        self.slots = int(pool.slots)
        self.layer = pool.layer
        self._feat = feat
        self._now = float(now)
        self.pending = _PendingProxy(feat.pending)   # 仅供旧代码 len()；数值走 pending_n()

    def busy_frac(self) -> float:
        return float(self._feat.busy_frac)

    def busy_count(self):
        raise PermissionError("busy_count 在受限视图不可见；禁止从 busy_frac 反推真实整数")

    def busy_n(self):
        raise AttributeError("busy_n() 已拆分；请使用 busy_frac() 或 load_estimate()")

    def pending_n(self):
        return self._feat.pending

    def pending_count(self):
        return self._feat.pending

    def load_estimate(self) -> float:
        """可见信息下的负载估计：busy_frac*slots + pending（非隐藏真实 busy_count）。"""
        return float(self._feat.busy_frac) * self.slots + float(self._feat.pending)

    def next_completion(self):
        if self._feat.busy_frac <= 0:
            return float("inf")
        return self._now + self._feat.min_avail_rel

    def feat(self, now):
        return self._feat


class Simulator:
    def __init__(self, queue_order: str = "fifo"):
        self.queue_order = queue_order

    def run(self, tasks, choose_layer, load_view=None):
        """choose_layer(task, edges, cloud) -> 'local'|'edge1'|'edge2'|'cloud'；edges 为 _Pool 列表。

        load_view（LoadView，可选）：非空时，决策者只能看到延迟/噪声后的负载视图（A1.1）。
        """
        edges = [_Pool(k, f"edge{i+1}") for i, k in enumerate(C.EDGE_SLOTS)]
        cloud = _Pool(C.CLOUD_SLOTS, "cloud")
        pools = edges + [cloud]
        local_out = []
        arrivals = sorted(tasks, key=lambda x: (x.arrival, x.tid))
        ai, n = 0, len(arrivals)
        horizon = C.SIM_HOURS * 3600.0
        if load_view is not None:
            load_view.record(0.0, {p.layer: p.feat(0.0) for p in pools})

        while ai < n or any(p.pending or p.busy for p in pools):
            next_arr = arrivals[ai].arrival if ai < n else float("inf")
            t = min([next_arr] + [p.next_completion() for p in pools])
            if t == float("inf"):
                break
            for p in pools:
                p.drain(t)
            for p in pools:
                p.dispatch(t, self.queue_order)
            if load_view is not None:
                # 完成/派发事件也进历史：信息时刻精确到 t−delay
                load_view.record(t, {p.layer: p.feat(t) for p in pools})
            while ai < n and arrivals[ai].arrival <= t:
                task = arrivals[ai]
                ai += 1
                if load_view is not None:
                    load_view.record(t, {p.layer: p.feat(t) for p in pools})
                    view = load_view.query(t)

                    def vproxy(pool):
                        return _PoolView(pool, view.get(pool.layer, PoolFeat(0.0, 0.0, 0.0)), t)

                    layer = choose_layer(task, [vproxy(p) for p in edges], vproxy(cloud))
                else:
                    layer = choose_layer(task, edges, cloud)
                if layer == "local":
                    local_out.append((task, "local", task.arrival, task.arrival + C.LOCAL_RULE_LATENCY))
                elif layer == "edge1":
                    edges[0].offer(task, t, self.queue_order)
                elif layer == "edge2":
                    edges[1].offer(task, t, self.queue_order)
                else:
                    cloud.offer(task, t, self.queue_order)

        out = local_out + [rec for p in pools for rec in p.out]
        out.sort(key=lambda x: x[0].tid)
        util = {f"{p.layer}_util": p.busy_time() / (p.slots * horizon) for p in pools}
        return out, util
