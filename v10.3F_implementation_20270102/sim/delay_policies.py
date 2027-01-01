# -*- coding: utf-8 -*-
"""延迟补偿贪心（arm1b）两个变体（2026-12-05）。

背景：arm1 直接用 5 s 前的快照算 EPT；EMA 已证明劣化主因是“陈旧”而非“噪声”。
这里补两种便宜的补偿：
1) extrap：用观测队列的增长速率外推 q̂ = q_obs + rate×Δt；
2) rate：用观测到的任务到达率 × 队列份额外推 q̂_i = q_i + λ_total×share_i×Δt。
"""
import collections

from policies import feasible_layers, _ept, _loads


def make_delay_extrap_greedy(delay: float = 5.0):
    state = {"t": None, "loads": None, "rate": [0.0, 0.0, 0.0]}

    def choose(task, edges, cloud):
        e_loads, c_load = _loads(edges, cloud)
        loads = [float(e_loads[0]), float(e_loads[1]), float(c_load)]
        now = float(task.arrival)
        if state["t"] is not None and now > state["t"]:
            dt = now - state["t"]
            state["rate"] = [max(0.0, (loads[i] - state["loads"][i]) / dt) for i in range(3)]
        q = [loads[i] + state["rate"][i] * delay for i in range(3)]
        state["t"] = now
        state["loads"] = loads
        return min(feasible_layers(task), key=lambda L: _ept(task, L, q[:2], q[2]))

    return choose


def make_delay_rate_greedy(delay: float = 5.0, window: float = 60.0):
    arrivals = collections.deque()

    def choose(task, edges, cloud):
        e_loads, c_load = _loads(edges, cloud)
        loads = [float(e_loads[0]), float(e_loads[1]), float(c_load)]
        now = float(task.arrival)
        arrivals.append(now)
        while arrivals and now - arrivals[0] > window:
            arrivals.popleft()
        total_rate = len(arrivals) / max(window, 1e-9)
        s = sum(loads)
        shares = [x / s for x in loads] if s > 0 else [1.0 / 3.0] * 3
        q = [loads[i] + total_rate * shares[i] * delay for i in range(3)]
        return min(feasible_layers(task), key=lambda L: _ept(task, L, q[:2], q[2]))

    return choose


def make_delay_ema_greedy(delay: float = 5.0, alpha: float = 0.3, window: float = 60.0):
    """arm1b-rate + EMA 组合：先平滑观测负载，再做到达率份额外推。"""
    ema = {"v": None}
    arrivals = collections.deque()

    def choose(task, edges, cloud):
        e_loads, c_load = _loads(edges, cloud)
        loads = [float(e_loads[0]), float(e_loads[1]), float(c_load)]
        if ema["v"] is None:
            ema["v"] = loads
        else:
            ema["v"] = [alpha * x + (1.0 - alpha) * y for x, y in zip(loads, ema["v"])]
        sm = ema["v"]
        now = float(task.arrival)
        arrivals.append(now)
        while arrivals and now - arrivals[0] > window:
            arrivals.popleft()
        total_rate = len(arrivals) / max(window, 1e-9)
        s = sum(sm)
        shares = [x / s for x in sm] if s > 0 else [1.0 / 3.0] * 3
        q = [sm[i] + total_rate * shares[i] * delay for i in range(3)]
        return min(feasible_layers(task), key=lambda L: _ept(task, L, q[:2], q[2]))

    return choose
