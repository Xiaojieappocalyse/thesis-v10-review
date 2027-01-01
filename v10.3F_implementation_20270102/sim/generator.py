# -*- coding: utf-8 -*-
"""任务生成 v3：合成双峰 NHPP（告警/问答）+ 巡检班次批量 + 告警突发簇。

任务自带到两个边缘节点的传输距离因子（tf1/tf2），构成"就近 vs 负载"的选择维度。
"""
import json
import math
import os
import random
from dataclasses import dataclass
from typing import List

import config as C


@dataclass
class Task:
    tid: int
    type_key: str
    arrival: float      # 相对仿真起点（秒）
    data_bytes: int
    input_tokens: int
    output_tokens: int
    deadline: float
    level: str
    local_rule_ok: bool
    tf1: float = 1.0    # 到边缘1的传输距离因子
    tf2: float = 1.0    # 到边缘2的传输距离因子
    cloud_net: float = 1.0  # 云路径网络开销(s)，U(0.5,1.5)
    output_est: float = None  # v11 策略侧可见的输出长度估计；output_tokens 仍是真值
    # ---- v10.3-F（26D）场景字段；默认值保持旧 18D 行为兼容 ----
    zone: str = "management"          # 业务安全域元数据（不新增观测维；E4-neutral 不改写）
    cloud_allowed: bool = True        # 任务级远端访问许可（业务 mask；E4-neutral 强制=1）
    edge_allowed: tuple = (True, True)  # 安全域策略产生的边缘位（业务 mask；E4-neutral 关闭）


def _fluct_profile():
    """UK-DALE（公开电力负荷数据）逐时波动强度归一化 [0,1]：|Δp(h)| / maxΔp。

    用于调制到达强度（公开负荷数据驱动的波动特质），与合成业务双峰形态相乘；
    声明两层近似：居民负荷→台区业务负荷（形态/波动仅作参考，非因果驱动）。
    """
    prof = load_ukdale_profile()
    if not prof:
        return None
    hours = sorted(prof)
    diffs = {h: abs(prof[h] - prof[(h - 1) % 24]) for h in hours}
    mx = max(diffs.values()) or 1.0
    return {h: diffs[h] / mx for h in hours}



def _synth_shape(hour: float) -> float:
    """合成双峰形态：上午 9 点与晚 20 点双峰。"""
    morning = math.exp(-0.5 * ((hour - 9.0) / 1.2) ** 2)
    evening = math.exp(-0.5 * ((hour - 20.0) / 1.5) ** 2)
    return min(1.0, 0.65 * morning + 0.35 * evening + 0.15)


def load_ukdale_profile():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ukdale_house2_hourly.json")
    if not os.path.isfile(p):
        return None
    prof = json.load(open(p, encoding="utf-8"))
    mx = max(prof.values()) or 1.0
    return {int(k): v / mx for k, v in prof.items()}


_FLUCT = _fluct_profile()


def _min_latency(cfg, local_ok=None) -> float:
    """单任务、并发=1 时各层最小可行时延（含最优边缘距离因子与本地规则）。

    local_ok=None 沿用类型级 local_rule_ok（兼容旧调用）；显式 False 表示该任务
    没有本地规则能力，lb 只取边缘/云。
    """
    base_tx = cfg.data_bytes[1] * 8 / C.R_UP_BPS
    tx_best = base_tx * C.TF_RANGE[0]
    edge = min(
        tx_best + cfg.input_tokens[1] / C.EDGE_PREFILL_TPS[layer]
        + cfg.output_tokens[1] * C.EDGE_DECODE_TABLE[layer][1]
        for layer in ("edge1", "edge2")
    )
    cloud = (base_tx + 2 * C.WAN_RTT + C.CLOUD_NET_RANGE[0]
             + cfg.input_tokens[1] / C.cloud_prefill_tps(cfg.key)
             + cfg.output_tokens[1] * C.CLOUD_OUTPUT_MULT * C.cloud_decode_table(cfg.key)[1])
    layers = [edge, cloud]
    use_local = cfg.local_rule_ok if local_ok is None else bool(local_ok)
    if use_local:
        layers.append(C.LOCAL_RULE_LATENCY)
    return min(layers)


def deadline_table() -> dict:
    """§四 复核表的唯一来源；按“类型 × 本地能力”给出有效区间与下限。"""
    F = C.DEADLINE_MIN_FACTOR
    tab = {}
    for key, cfg in C.TASK_TYPES.items():
        lb_nl = _min_latency(cfg, local_ok=False)
        lb_l = min(lb_nl, C.LOCAL_RULE_LATENCY) if cfg.local_rule_ok else None
        lb_primary = lb_l if cfg.local_rule_ok else lb_nl
        lo, hi = cfg.deadline_range
        new_lo = lb_primary * F
        if new_lo > hi:
            eff = (new_lo, lb_primary * 2.0)          # 塌缩
        elif new_lo > lo:
            eff = (new_lo, hi)                        # 只抬下界
        else:
            eff = (lo, hi)
        if cfg.local_rule_ok:
            range_local = (lo, hi)
            nl_lo = max(lo, lb_nl * F)
            range_nonlocal = (nl_lo, hi) if nl_lo <= hi else (nl_lo, lb_nl * 2.0)
        else:
            range_local = None
            range_nonlocal = eff
        tab[key] = {
            "lb_local_ok": lb_l, "lb_nonlocal": lb_nl,
            "range": list(eff),
            "range_local_ok": list(range_local) if range_local else None,
            "range_nonlocal": list(range_nonlocal),
            "floor_local_ok": None if lb_l is None else lb_l * F,
            "floor_nonlocal": lb_nl * F,
        }
    return tab


def _apply_deadline_rule():
    """按标定下界复核 deadline 区间（预注册 §四）；每次 generate 重算。"""
    C.DEADLINE_RANGE_OVERRIDE.clear()
    C.DEADLINE_RANGE_BY_LOCAL.clear()
    C.DEADLINE_FLOOR.clear()
    if C.DEADLINE_RULE != "calibrated":       # v10：类型级 lb（含 local），不设 override
        for key, cfg in C.TASK_TYPES.items():
            f = _min_latency(cfg) * C.DEADLINE_MIN_FACTOR
            C.DEADLINE_FLOOR[(key, True)] = f
            C.DEADLINE_FLOOR[(key, False)] = f
        return
    tab_all = deadline_table()
    for key, cfg in C.TASK_TYPES.items():
        tab = tab_all[key]
        if tuple(tab["range"]) != tuple(cfg.deadline_range):
            C.DEADLINE_RANGE_OVERRIDE[key] = tuple(tab["range"])
        if cfg.local_rule_ok:
            C.DEADLINE_RANGE_BY_LOCAL[(key, True)] = tuple(tab["range_local_ok"])
            C.DEADLINE_FLOOR[(key, True)] = tab["floor_local_ok"]
        C.DEADLINE_RANGE_BY_LOCAL[(key, False)] = tuple(tab["range_nonlocal"])
        C.DEADLINE_FLOOR[(key, False)] = tab["floor_nonlocal"]


def _make(rng: random.Random, tid: int, key: str, arrival: float, deadline_scale: float = 1.0) -> Task:
    c = C.TASK_TYPES[key]
    # 第 1 个随机数：均匀 0–1；v10 用原区间线性映射，v11 按“有效区间内均匀采样”。
    # 保持 v10 的 RNG 调用顺序与次数不变。
    u = rng.uniform(0.0, 1.0)
    data_bytes = rng.randint(*c.data_bytes)
    input_tokens = rng.randint(*c.input_tokens)
    output_tokens = rng.randint(*c.output_tokens)
    local_ok = (c.local_rule_ok and rng.random() < C.LOCAL_RULE_PROB)
    tf1 = rng.uniform(*C.TF_RANGE)
    tf2 = rng.uniform(*C.TF_RANGE)
    cloud_net = rng.uniform(*C.CLOUD_NET_RANGE)

    if C.DEADLINE_RULE == "calibrated":
        lo, hi = C.DEADLINE_RANGE_BY_LOCAL[(key, bool(local_ok))]
        deadline = (lo + u * (hi - lo)) * deadline_scale
    else:
        lo, hi = c.deadline_range
        deadline = max((lo + u * (hi - lo)) * deadline_scale,
                       _min_latency(c) * C.DEADLINE_MIN_FACTOR)

    output_est = (float(output_tokens) if C.OUTPUT_LENGTH_MODE == "oracle"
                  else C.estimate_output(key, input_tokens))
    return Task(
        tid=tid, type_key=key, arrival=arrival,
        data_bytes=data_bytes,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        deadline=deadline,
        level=c.level,
        local_rule_ok=local_ok,
        tf1=tf1, tf2=tf2,
        cloud_net=cloud_net,
        output_est=output_est,
    )


def generate(seed: int, use_ukdale: bool = False,
             load_mult: float = 1.0, burst_mult: float = 1.0,
             deadline_scale: float = 1.0, mix_scale: dict = None) -> List[Task]:
    _apply_deadline_rule()
    rng = random.Random(seed)
    prof = load_ukdale_profile() if use_ukdale else None
    total = C.SIM_HOURS * 3600.0
    mix = mix_scale or {}
    alarm_lam = C.ALARM_LAMBDA * mix.get("alarm", 1.0)
    qa_lam = C.QA_LAMBDA * mix.get("qa", 1.0)
    insp_mul = mix.get("inspection", 1.0)
    insp_size = (max(1, int(round(C.INSPECTION_BATCH_SIZE[0] * insp_mul))),
                 max(1, int(round(C.INSPECTION_BATCH_SIZE[1] * insp_mul))))

    def lam_mod(t_rel: float) -> float:
        hour = (C.SIM_START_HOUR * 3600 + t_rel) / 3600.0 % 24
        if prof:
            h0, h1 = int(hour) % 24, (int(hour) + 1) % 24
            frac = hour - int(hour)
            return prof.get(h0, 0.5) * (1 - frac) + prof.get(h1, 0.5) * frac
        base = _synth_shape(hour)
        if _FLUCT:
            h0, h1 = int(hour) % 24, (int(hour) + 1) % 24
            frac = hour - int(hour)
            z = _FLUCT.get(h0, 0.0) * (1 - frac) + _FLUCT.get(h1, 0.0) * frac
            base *= (1.0 + C.FLUCT_GAIN * z)
        return base

    tasks: List[Task] = []
    tid = 0

    # 告警：NHPP thinning + 2% 概率触发突发簇
    t = 0.0
    while True:
        t += rng.expovariate(alarm_lam * load_mult)
        if t >= total:
            break
        if rng.random() > lam_mod(t):
            continue
        n = rng.randint(2, 5) if rng.random() < min(0.5, 0.02 * burst_mult) else 1
        for _ in range(n):
            tasks.append(_make(rng, tid, "alarm", t, deadline_scale))
            tid += 1

    # 问答：NHPP
    t = 0.0
    while True:
        t += rng.expovariate(qa_lam * load_mult)
        if t >= total:
            break
        if rng.random() > lam_mod(t):
            continue
        tasks.append(_make(rng, tid, "qa", t, deadline_scale))
        tid += 1

    # 巡检：班次批量到达
    bt = 0.0
    while bt < total:
        for _ in range(max(1, int(rng.randint(*insp_size) * load_mult))):
            tasks.append(_make(rng, tid, "inspection", bt + rng.uniform(0, 30), deadline_scale))
            tid += 1
        bt += C.INSPECTION_BATCH_EVERY_S

    tasks.sort(key=lambda x: (x.arrival, x.tid))
    return tasks
