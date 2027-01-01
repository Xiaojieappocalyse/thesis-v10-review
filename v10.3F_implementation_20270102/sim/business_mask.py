# -*- coding: utf-8 -*-
"""v10.3-F 动作合法性：business_mask / physical_mask / final_mask。

动作顺序固定为 (local, edge1, edge2, cloud)，与 gym_env / policies 一致。
设计依据（v10.3-F）：
- business_mask：业务访问许可（cloud_allowed + 安全域边缘位）；E4-neutral 只关闭本层；
- physical_mask：节点物理能力/可用性（当前模型：local 需要 local_rule_ok）；
- final_mask = business_mask & physical_mask；所有策略必须使用同一 final_mask。

注意：这是 v10.3-F 的独立模块；旧 18D 的 gym_env/action_masks 尚未改为调用本模块
（见 32_v10.3F_工程实现_20270102/engineering_gap_report.md 的待办）。
"""
from typing import Dict

import numpy as np

ACTIONS = ("local", "edge1", "edge2", "cloud")
ACTION_TO_LAYER = {"local": "local", "edge1": "edge1", "edge2": "edge2", "cloud": "cloud"}


def _cloud_allowed_for(task, scenario: str, override=None) -> bool:
    if override is not None:
        return bool(override)
    # E0 通用 MEC / E3 仅运行状态 / E4-neutral 反事实：无安全域业务限制
    if scenario in ("E0", "E3", "E4-neutral"):
        return True
    # E1 / E4（以及默认）：按任务业务属性；缺失/None 不得静默默认允许
    if not hasattr(task, "cloud_allowed") or getattr(task, "cloud_allowed") is None:
        raise ValueError("E1/E4 任务缺少显式 cloud_allowed；禁止默认允许上云")
    return bool(getattr(task, "cloud_allowed"))


def _edge_allowed_for(task, scenario: str):
    if scenario in ("E0", "E3", "E4-neutral"):
        return (True, True)
    edge = getattr(task, "edge_allowed", (True, True))
    if edge is None:
        return (True, True)
    if len(edge) != 2:
        raise ValueError("edge_allowed 必须是长度为 2 的布尔序列")
    return (bool(edge[0]), bool(edge[1]))


def business_mask(task, scenario: str = "E4", cloud_allowed=None) -> np.ndarray:
    """业务访问许可：[local, edge1, edge2, cloud]（bool）。"""
    if scenario not in ("E0", "E1", "E3", "E4", "E4-neutral"):
        raise ValueError(f"unknown scenario: {scenario!r}")
    e1, e2 = _edge_allowed_for(task, scenario)
    cloud = _cloud_allowed_for(task, scenario, cloud_allowed)
    return np.array([True, e1, e2, cloud], dtype=bool)


def physical_mask(task, state=None) -> np.ndarray:
    """节点物理能力/可用性（当前：local 需要 local_rule_ok；边缘/云物理存在）。"""
    # 保留 state 参数以便后续接入节点故障/容量降级（当前不作为物理降级依据）
    local_ok = bool(getattr(task, "local_rule_ok", False))
    return np.array([local_ok, True, True, True], dtype=bool)


def final_mask(task, scenario: str = "E4", state=None, cloud_allowed=None) -> np.ndarray:
    """final_mask = business_mask & physical_mask。"""
    return business_mask(task, scenario=scenario, cloud_allowed=cloud_allowed) & physical_mask(task, state=state)


def get_masks(task, scenario: str = "E4", state=None, cloud_allowed=None) -> Dict[str, np.ndarray]:
    b = business_mask(task, scenario=scenario, cloud_allowed=cloud_allowed)
    p = physical_mask(task, state=state)
    return {"business_mask": b, "physical_mask": p, "final_mask": b & p}


def legal_actions(mask: np.ndarray):
    """返回合法动作编号列表；无合法动作返回空列表（上层必须记录 unserved/rejected）。"""
    m = np.asarray(mask, dtype=bool)
    if m.shape != (4,):
        raise ValueError(f"mask shape must be (4,), got {m.shape}")
    return [i for i, ok in enumerate(m) if ok]


def fallback_action(mask: np.ndarray, fallback: int = 1):
    """强制动作/回退用：优先 fallback 若合法，否则取第一个合法动作；全非法返回 None。

    说明：v10.3-F 不允许把非法动作静默改为 edge1；调用方必须记录 forced_fallback 或
    unserved/rejected。本函数只返回候选动作，不写日志。
    """
    m = np.asarray(mask, dtype=bool)
    if 0 <= fallback < len(m) and m[fallback]:
        return int(fallback)
    legal = legal_actions(m)
    return int(legal[0]) if legal else None
