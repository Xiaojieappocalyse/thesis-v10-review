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
    """仅追加完成记录，并维护与规范化 JSON SHA256 等价的流式摘要。

    - 不暴露内部 list；禁止属性赋值、索引赋值与切片赋值；记录为不可变 tuple；
    - append() 原子追加记录并更新流式摘要，摘要等价于
      _canonical_json_sha256([[int(tid), str(layer), round(s, 9), round(e, 9)], ...])；
    - digest() 做 O(1) 尾记录与长度一致性校验，发现底层存储被替换时立即报错；
    - __len__ / __iter__ / __getitem__ / busy_time() 消费者行为与原 list 一致。
    """
    __slots__ = ("__records", "__rows", "__hasher", "__count", "__last_row")

    def __init__(self):
        object.__setattr__(self, "_AppendOnlyOut__records", [])
        object.__setattr__(self, "_AppendOnlyOut__rows", [])
        object.__setattr__(self, "_AppendOnlyOut__hasher", hashlib.sha256(b"["))
        object.__setattr__(self, "_AppendOnlyOut__count", 0)
        object.__setattr__(self, "_AppendOnlyOut__last_row", None)

    def __setattr__(self, name, value):
        raise AttributeError("AppendOnlyOut is append-only; attribute assignment is forbidden")

    def append(self, rec):
        if not isinstance(rec, tuple) or len(rec) != 4:
            raise TypeError("AppendOnlyOut.append expects (task, layer, start, end) tuple")
        task, layer, start, end = rec
        row = (int(task.tid), str(layer), round(float(start), 9), round(float(end), 9))
        row_bytes = json.dumps(list(row), ensure_ascii=False, sort_keys=True,
                               separators=(",", ":"), default=str).encode("utf-8")
        hasher = self.__hasher
        if self.__count:
            hasher.update(b",")
        hasher.update(row_bytes)
        self.__records.append((task, str(layer), float(start), float(end)))
        self.__rows.append(row)
        object.__setattr__(self, "_AppendOnlyOut__last_row", row)
        object.__setattr__(self, "_AppendOnlyOut__count", self.__count + 1)

    def _verify_integrity(self):
        if (len(self.__records) != self.__count
                or len(self.__rows) != self.__count):
            raise AssertionError("AppendOnlyOut history length tampered")
        if self.__count:
            rec = self.__records[-1]
            tail = (int(rec[0].tid), str(rec[1]),
                    round(float(rec[2]), 9), round(float(rec[3]), 9))
            if tail != self.__last_row or self.__rows[-1] != self.__last_row:
                raise AssertionError("AppendOnlyOut history tail tampered")

    @property
    def out_count(self) -> int:
        self._verify_integrity()
        return self.__count

    def out_digest(self) -> str:
        self._verify_integrity()
        hasher = self.__hasher.copy()
        hasher.update(b"]")
        return hasher.hexdigest()

    def __len__(self):
        return self.__count

    def __iter__(self):
        self._verify_integrity()
        return iter(self.__records)

    def __getitem__(self, idx):
        self._verify_integrity()
        return self.__records[idx]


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
