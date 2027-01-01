# -*- coding: utf-8 -*-
"""v10.3-F 26D 观测构造（无 E2 / 无 dim27）。

26 维 = 18b 基础（原样保留，1–18）+ 8 个新增有效维：
19–21 edge1/edge2/cloud 的 pending 归一化 `p/(1+p)`；
22–24 grid_load_level one-hot（low/mid/high）；
25 fault_state 0/1；
26 cloud_allowed 0/1（E4-neutral 强制=1）。

本模块先作为独立构造器与测试底座；gym_env/eval_ppo 的 18D 接口迁移见 gap report。
"""
import numpy as np

import obs_view as _base
from business_mask import _cloud_allowed_for

OBS_VERSION_V103F = "26d-v10.3F"
OBS_DIM_V103F = 26

OBS_SCHEMA_V103F = [
    # dims 1-18 are the frozen 18b base (see obs_view.py)
    {"dim": 1, "name": "task_type_alarm", "range": "{0,1}", "norm": "one-hot"},
    {"dim": 2, "name": "task_type_inspection", "range": "{0,1}", "norm": "one-hot"},
    {"dim": 3, "name": "task_type_qa", "range": "{0,1}", "norm": "one-hot"},
    {"dim": 4, "name": "data_bytes", "range": "[0,1]", "norm": "/3e6"},
    {"dim": 5, "name": "input_tokens", "range": "[0,1]", "norm": "/1200"},
    {"dim": 6, "name": "output_est", "range": "[0,1]", "norm": "/800"},
    {"dim": 7, "name": "deadline", "range": "[0,1]", "norm": "/60"},
    {"dim": 8, "name": "level_L1", "range": "{0,1}", "norm": "indicator"},
    {"dim": 9, "name": "local_rule_ok", "range": "{0,1}", "norm": "indicator"},
    {"dim": 10, "name": "edge1_min_avail", "range": "[0,3]", "norm": "min(rel/10,3)"},
    {"dim": 11, "name": "edge1_busy_frac", "range": "[0,1]", "norm": "busy/slots"},
    {"dim": 12, "name": "edge2_min_avail", "range": "[0,3]", "norm": "min(rel/10,3)"},
    {"dim": 13, "name": "edge2_busy_frac", "range": "[0,1]", "norm": "busy/slots"},
    {"dim": 14, "name": "cloud_min_avail", "range": "[0,3]", "norm": "min(rel/10,3)"},
    {"dim": 15, "name": "cloud_busy_frac", "range": "[0,1]", "norm": "busy/slots"},
    {"dim": 16, "name": "tf1", "range": "[0,1]", "norm": "(tf1-0.75)/0.5 clipped"},
    {"dim": 17, "name": "tf2", "range": "[0,1]", "norm": "(tf2-0.75)/0.5 clipped"},
    {"dim": 18, "name": "progress", "range": "[0,1]", "norm": "now/(SIM_HOURS*3600)"},
    {"dim": 19, "name": "edge1_pending", "range": "[0,1)", "norm": "p/(1+p)"},
    {"dim": 20, "name": "edge2_pending", "range": "[0,1)", "norm": "p/(1+p)"},
    {"dim": 21, "name": "cloud_pending", "range": "[0,1)", "norm": "p/(1+p)"},
    {"dim": 22, "name": "grid_load_low", "range": "{0,1}", "norm": "one-hot"},
    {"dim": 23, "name": "grid_load_mid", "range": "{0,1}", "norm": "one-hot"},
    {"dim": 24, "name": "grid_load_high", "range": "{0,1}", "norm": "one-hot"},
    {"dim": 25, "name": "fault_state", "range": "{0,1}", "norm": "indicator"},
    {"dim": 26, "name": "cloud_allowed", "range": "{0,1}", "norm": "indicator"},
]


def pending_norm(p) -> float:
    p = max(0.0, float(p))
    return p / (1.0 + p)


def build_obs_vector_v103f(task, feats: dict, state=None, mask_tf: bool = False,
                           progress: float = 0.0, scenario: str = "E4",
                           cloud_allowed=None) -> np.ndarray:
    """构造 26D 观测。state 可为 StateSnapshot（run_state_model）或 None（默认 low/0）。"""
    base18 = _base.build_obs_vector(task, feats, mask_tf=mask_tf, progress=progress)
    if base18.shape != (18,):
        raise RuntimeError(f"base obs must be 18D, got {base18.shape}")

    if state is None:
        grid_level, fault = 0, 0
    else:
        grid_level = int(getattr(state, "grid_load_level", 0))
        fault = int(getattr(state, "fault_state", 0))
    if grid_level not in (0, 1, 2):
        raise ValueError(f"grid_load_level must be 0/1/2, got {grid_level}")
    if fault not in (0, 1):
        raise ValueError(f"fault_state must be 0/1, got {fault}")

    one_hot = [1.0 if grid_level == k else 0.0 for k in range(3)]
    cloud = 1.0 if _cloud_allowed_for(task, scenario, cloud_allowed) else 0.0
    extras = np.array([
        pending_norm(feats["edge1"].pending),
        pending_norm(feats["edge2"].pending),
        pending_norm(feats["cloud"].pending),
        one_hot[0], one_hot[1], one_hot[2],
        float(fault),
        cloud,
    ], dtype=np.float32)
    out = np.concatenate([base18.astype(np.float32), extras])
    if out.shape != (OBS_DIM_V103F,):
        raise RuntimeError(f"26D obs shape mismatch: {out.shape}")
    return out


def scenario_obs_state(scenario: str, state_model=None, t: float = 0.0):
    """场景 → 观测状态快照：E0/E1 常量 low/0；E3/E4/E4-neutral 使用 state_model；"""
    if scenario in ("E0", "E1") or state_model is None:
        from load_state_model import StateSnapshot
        return StateSnapshot(t=float(t), load_index=0.0, grid_load_level=0,
                             fault_state=0, state="normal")
    return state_model.at(t)
