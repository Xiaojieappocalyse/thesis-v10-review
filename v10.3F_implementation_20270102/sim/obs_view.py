# -*- coding: utf-8 -*-
"""观测特征唯一实现（v11 P0-1，18b）。

训练（gym_env）、完美评估（eval_ppo.build_obs）与受限评估（load_view + _PoolView）
都从这里取特征，保证同一动作序列下逐位一致。

口径（与开题 2.2(2)/2.2(4) 对齐）：
- 每层负载 = (busy_frac, pending, min_avail_rel)；
- busy_frac = 正在执行的任务数 / 槽位数；
- pending = 已到达但尚未开跑的任务数（PPO obs 不用，贪心/arm1b 用）；
- min_avail_rel = 正在执行的任务中最早完成时刻距 now 的秒数；无在跑任务 = 0；
- 第 18 维为墙钟进度 now / SIM_HOURS*3600（O2）。
"""
import bisect
from dataclasses import dataclass

import numpy as np

import config as C

OBS_VERSION = "18b"     # 与 v10/v11C 的 18a 不兼容：min-avail 取在跑任务、第 18 维为墙钟
VIEW_VERSION = 2
LAYERS = ("edge1", "edge2", "cloud")


@dataclass(frozen=True)
class PoolFeat:
    busy_frac: float       # 在跑任务数 / 槽位数
    pending: float         # 排队任务数（已到达、未开跑）
    min_avail_rel: float   # 最早的“在跑”任务距 now 的剩余秒数；无在跑 = 0


def feat_from_pool(pool, now: float) -> PoolFeat:
    """事件仿真侧：_Pool 完美视图特征（busy_count 整数 / total_slots）。"""
    b = pool.busy_count()
    rel = max(0.0, pool.next_completion() - now) if b > 0 else 0.0
    return PoolFeat(float(b) / pool.slots, float(pool.pending_count()), rel)


class Chain:
    """单槽位的预约链：链内 (arrival, start, end)，end 严格递增。"""

    __slots__ = ("arrivals", "ends", "triples")

    def __init__(self):
        self.arrivals = []
        self.ends = []
        self.triples = []

    def add(self, arrival: float, start: float, end: float):
        self.arrivals.append(arrival)
        self.ends.append(end)
        self.triples.append((arrival, start, end))


def feat_at(chains, tau: float) -> PoolFeat:
    """训练侧：由每槽位预约链计算 tau 时刻的负载特征。

    在跑任务 = 链上第一个 end > tau 且 arrival <= tau 的预约；其前一条 end <= tau，
    所以 start <= tau。pending = 已到达但排在它后面的预约。
    """
    busy, pend, ends = 0, 0, []
    for ch in chains:
        j = bisect.bisect_right(ch.arrivals, tau)   # 已到达的预约数
        k = bisect.bisect_right(ch.ends, tau)       # 第一个 end > tau 的下标；恒 k <= j
        if k < j:
            busy += 1
            ends.append(ch.triples[k][2])
            pend += j - k - 1
    return PoolFeat(busy / len(chains), float(pend),
                    (min(ends) - tau) if ends else 0.0)


def apply_noise(f: PoolFeat, rng, noise: float) -> PoolFeat:
    """只对归一化特征乘性加扰；绝对时间戳不参与。真值为 0 的特征保持 0。"""
    if noise <= 0:
        return f

    def j(x):
        return max(0.0, float(x) * (1.0 + rng.uniform(-noise, noise)))

    return PoolFeat(min(1.0, j(f.busy_frac)), j(f.pending), j(f.min_avail_rel))


def build_obs_vector(task, feats: dict, mask_tf: bool = False,
                     progress: float = 0.0) -> np.ndarray:
    """18 维 obs 的唯一入口；feats = {layer: PoolFeat}。"""
    def blk(layer):
        f = feats[layer]
        return (min(f.min_avail_rel / 10.0, 3.0), f.busy_frac)

    return np.array([
        1.0 if task.type_key == "alarm" else 0.0,
        1.0 if task.type_key == "inspection" else 0.0,
        1.0 if task.type_key == "qa" else 0.0,
        task.data_bytes / 3e6,
        task.input_tokens / 1200.0,
        (task.output_est if task.output_est is not None else task.output_tokens) / 800.0,
        task.deadline / 60.0,
        1.0 if task.level == "L1" else 0.0,
        1.0 if task.local_rule_ok else 0.0,
        *blk("edge1"), *blk("edge2"), *blk("cloud"),
        0.5 if mask_tf else min(max((task.tf1 - 0.75) / 0.5, 0.0), 1.0),
        0.5 if mask_tf else min(max((task.tf2 - 0.75) / 0.5, 0.0), 1.0),
        min(max(float(progress), 0.0), 1.0),   # 18：墙钟进度 now / 7200
    ], dtype=np.float32)
