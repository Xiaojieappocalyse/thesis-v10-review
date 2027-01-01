# -*- coding: utf-8 -*-
"""v10.3-F 运行状态模型（E3/E4 的研究者设定，非真实电网概率）。

定义（预注册候选，数值均为研究假设，后续冻结）：
- grid_load_level ∈ {0=low, 1=mid, 2=high}：由合成双峰负荷指数按固定阈值离散化；
- fault_state ∈ {0,1}：离散 60 s 步长的两状态马尔可夫链（进入/退出概率固定）；
- state_label：fault_state=1 → abnormal；否则 grid_load_level=2 → busy；否则 normal；
- 告警到达调制：λ_alarm(t) = λ0 × f_load(grid_load_level) × f_fault(fault_state)；
  仅 E3/E4 启用；E0/E1 用常量 low/0（由调用方决定是否使用本模型）。

本模块是 E3 机制的独立实现与测试底座；生成器/环境接入是后续步骤（见 gap report）。
"""
from bisect import bisect_right
from dataclasses import dataclass
import math
import random

import config as C

STATE_STEP_S = 60.0
LOAD_THRESHOLDS = (0.45, 0.65)      # low<0.45 ≤ mid<0.65 ≤ high；研究假设，预注册前冻结
F_LOAD = {0: 1.0, 1: 1.5, 2: 2.0}   # 研究假设
F_FAULT = {0: 1.0, 1: 2.5}          # 研究假设
FAULT_ENTER_P = 0.02                 # 每个 60s 步 normal→fault 概率（研究假设）
FAULT_EXIT_P = 0.20                  # 每个 60s 步 fault→normal 概率（研究假设）
LOAD_LEVEL_NAMES = ("low", "mid", "high")
STATE_NAMES = ("normal", "busy", "abnormal")


def synthetic_load_index(t_rel: float, start_hour: float = None) -> float:
    """合成双峰负荷指数 [0,1]；与 generator._synth_shape 同形（9 点/20 点双峰）。"""
    if start_hour is None:
        start_hour = float(getattr(C, "SIM_START_HOUR", 9.0))
    hour = (start_hour * 3600.0 + float(t_rel)) / 3600.0 % 24.0
    morning = math.exp(-0.5 * ((hour - 9.0) / 1.2) ** 2)
    evening = math.exp(-0.5 * ((hour - 20.0) / 1.5) ** 2)
    return min(1.0, 0.65 * morning + 0.35 * evening + 0.15)


def load_level_from_index(x: float, thresholds=LOAD_THRESHOLDS) -> int:
    lo, hi = thresholds
    if x < lo:
        return 0
    if x < hi:
        return 1
    return 2


def state_label(grid_load_level: int, fault_state: int) -> str:
    if int(fault_state) == 1:
        return "abnormal"
    return "busy" if int(grid_load_level) == 2 else "normal"


@dataclass(frozen=True)
class StateSnapshot:
    t: float
    load_index: float
    grid_load_level: int      # 0 low / 1 mid / 2 high
    fault_state: int          # 0/1
    state: str                # normal / busy / abnormal

    @property
    def grid_load_name(self) -> str:
        return LOAD_LEVEL_NAMES[self.grid_load_level]

    @property
    def load_multiplier(self) -> float:
        return F_LOAD[self.grid_load_level]

    @property
    def fault_multiplier(self) -> float:
        return F_FAULT[self.fault_state]

    @property
    def arrival_multiplier(self) -> float:
        return self.load_multiplier * self.fault_multiplier


class RunStateModel:
    """按固定步长采样运行状态时间线；查询任意 t 返回最近步状态（抽样保持确定）。"""

    def __init__(self, seed: int, horizon_s: float = None, step_s: float = STATE_STEP_S,
                 start_hour: float = None, load_thresholds=LOAD_THRESHOLDS,
                 p_fault_enter: float = FAULT_ENTER_P, p_fault_exit: float = FAULT_EXIT_P):
        if horizon_s is None:
            horizon_s = float(getattr(C, "SIM_HOURS", 2.0)) * 3600.0
        if step_s <= 0:
            raise ValueError("step_s must be > 0")
        self.seed = int(seed)
        self.horizon_s = float(horizon_s)
        self.step_s = float(step_s)
        self.start_hour = start_hour
        self.load_thresholds = tuple(load_thresholds)
        self.p_fault_enter = float(p_fault_enter)
        self.p_fault_exit = float(p_fault_exit)
        self._times = []
        self._snaps = []
        self._build()

    def _build(self):
        # 独立随机流（与任务生成器分开；调用方需在预注册中固定派生规则）
        rng = random.Random(self.seed ^ 0x5A17F103)
        n = int(math.floor(self.horizon_s / self.step_s)) + 1
        fault = 0
        for i in range(n):
            t = i * self.step_s
            idx = synthetic_load_index(t, self.start_hour)
            lvl = load_level_from_index(idx, self.load_thresholds)
            snap = StateSnapshot(t=t, load_index=idx, grid_load_level=lvl,
                                 fault_state=fault, state=state_label(lvl, fault))
            self._times.append(t)
            self._snaps.append(snap)
            # 步末转移（下一个采样点生效）
            if fault == 0:
                if rng.random() < self.p_fault_enter:
                    fault = 1
            else:
                if rng.random() < self.p_fault_exit:
                    fault = 0

    def __len__(self):
        return len(self._snaps)

    @property
    def snapshots(self):
        return list(self._snaps)

    def at(self, t: float) -> StateSnapshot:
        if not self._snaps:
            raise RuntimeError("empty state timeline")
        tt = max(0.0, float(t))
        idx = bisect_right(self._times, tt) - 1
        idx = min(max(idx, 0), len(self._snaps) - 1)
        return self._snaps[idx]

    def arrival_multiplier(self, t: float) -> float:
        return self.at(t).arrival_multiplier
