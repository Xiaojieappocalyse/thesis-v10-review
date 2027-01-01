# -*- coding: utf-8 -*-
"""基线策略 v3（多边缘）。

- edge 层选择：'edge1' / 'edge2'（距离因子 tf1/tf2 决定传输代价）
- 贪心类使用各池当前负载估计（busy+pending）
- EDF = 层选择同 nearest_feasible，边缘队列按最小 deadline 优先（run 时 queue_order='edf'）
"""
import random

import config as C
from env import transmit_time, energy_use


def feasible_layers(task):
    layers = ["edge1", "edge2", "cloud"]
    if task.local_rule_ok:
        layers.insert(0, "local")
    return layers


def nearest_edge(task) -> str:
    return "edge1" if task.tf1 <= task.tf2 else "edge2"


def _ept(task, layer, edge_loads, cloud_load):
    """预计完成时延（含当前负载估计）。edge_loads: [edge1负载, edge2负载] = busy+pending。"""
    if layer == "local":
        return C.LOCAL_RULE_LATENCY
    tx = transmit_time(task, layer)
    if layer in ("edge1", "edge2"):
        active = min(4, (edge_loads[0] if layer == "edge1" else edge_loads[1]) + 1)
        table = C.EDGE_DECODE_TABLE[layer]
        key = min(table, key=lambda k: abs(k - active))
        # v11：策略侧只用 output_est（条件均值），真值 output_tokens 仅环境使用
        return tx + task.input_tokens / C.EDGE_PREFILL_TPS[layer] + task.output_est * table[key]
    active = min(C.CLOUD_SLOTS, cloud_load + 1)
    table = C.cloud_decode_table(task.type_key)
    key = min(table, key=lambda k: abs(k - active))
    # 策略侧只用云网络区间均值；真值 cloud_net 只在 env.service_time/能耗中使用。
    cloud_net = 0.5 * (C.CLOUD_NET_RANGE[0] + C.CLOUD_NET_RANGE[1])
    return (tx + 2 * C.WAN_RTT + cloud_net
            + task.input_tokens / C.cloud_prefill_tps(task.type_key)
            + task.output_est * C.CLOUD_OUTPUT_MULT * table[key])


def _loads(edges, cloud):
    """完美池：busy_count+pending_count；受限视图：显式可见 load_estimate()。"""
    return ([p.load_estimate() for p in edges],
            cloud.load_estimate())


def make_policies(seed=0):
    rng = random.Random(seed + 12345)

    def greedy_key(task, layer, e_loads, c_load):
        ept = _ept(task, layer, e_loads, c_load)
        return ept

    def greedy_energy_key(task, layer, e_loads, c_load):
        ept = _ept(task, layer, e_loads, c_load)
        return ept + C.W_ENERGY * energy_use(task, layer, ept) / 1000.0

    return {
        # 静态分级规则：告警→本地规则；巡检→最近边缘；问答→云
        "static_rule": lambda t, e, c: ("local" if t.local_rule_ok
                                        else ("cloud" if t.type_key == "qa" else nearest_edge(t))),
        "all_edge": lambda t, e, c: nearest_edge(t),
        "all_cloud": lambda t, e, c: "cloud",
        "nearest_feasible": lambda t, e, c: ("local" if t.local_rule_ok else nearest_edge(t)),
        "greedy_ept": lambda t, e, c: min(
            feasible_layers(t),
            key=lambda L: greedy_key(t, L, *_loads(e, c)),
        ),
        "greedy_energy": lambda t, e, c: min(
            feasible_layers(t),
            key=lambda L: greedy_energy_key(t, L, *_loads(e, c)),
        ),
        # 层选择同 nearest_feasible，边缘队列走 EDF
        "edf": lambda t, e, c: ("local" if t.local_rule_ok else nearest_edge(t)),
        "random": lambda t, e, c: rng.choice(feasible_layers(t)),
    }


def make_ema_greedy(alpha: float = 0.3):
    """EMA 滤波贪心（鲁棒化基线）：对观测到的各层负载做指数平滑，再按 EPT 选层。

    alpha 越大越信任当前观测；alpha=1.0 退化为普通 greedy_ept。
    每次仿真/种子应新建一个实例（内部有状态）。
    """
    state = {"v": None}

    def choose(task, edges, cloud):
        e_loads, c_load = _loads(edges, cloud)
        vals = [float(e_loads[0]), float(e_loads[1]), float(c_load)]
        if state["v"] is None:
            state["v"] = vals
        else:
            state["v"] = [alpha * x + (1.0 - alpha) * y for x, y in zip(vals, state["v"])]
        e = state["v"][:2]
        c = state["v"][2]
        return min(feasible_layers(task), key=lambda L: _ept(task, L, e, c))

    return choose


QUEUE_ORDER = {
    "static_rule": "fifo",
    "all_edge": "fifo",
    "all_cloud": "fifo",
    "nearest_feasible": "fifo",
    "greedy_ept": "fifo",
    "greedy_energy": "fifo",
    "edf": "edf",
    "random": "fifo",
}
