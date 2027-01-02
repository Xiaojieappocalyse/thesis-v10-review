# -*- coding: utf-8 -*-
"""v10.3-F 评估侧 26D 观测与策略适配（D2-1）。

旧 eval_ppo.py 保留用于 18b 历史复现；本模块是 26D 评估入口，强制 schema 校验与
final_mask 动作合法性。
"""
import numpy as np

import config as C
from obs_v103f import (build_obs_vector_v103f, scenario_obs_state,
                       validate_obs_meta, OBS_SCHEMA_HASH)
from business_mask import final_mask
from load_state_model import RunStateModel
from policy_context import _tag_trusted_impl, require_guarded

LAYERS = ("local", "edge1", "edge2", "cloud")


def build_obs_v103f(task, edges, cloud, scenario="E4", state_model=None):
    feats = {p.layer: p.feat(task.arrival) for p in list(edges) + [cloud]}
    state = scenario_obs_state(scenario, state_model, task.arrival)
    progress = task.arrival / (C.SIM_HOURS * 3600.0)
    return build_obs_vector_v103f(task, feats, state=state,
                                  progress=progress, scenario=scenario)


def make_ppo_policy_v103f(model, scenario="E4", state_model=None, mask_tf=False):
    """返回 choose_layer(task, edges, cloud)；模型必须是 26D + 同 schema hash。"""
    meta = getattr(model, "obs_meta", None)
    validate_obs_meta(meta, expected_schema_hash=OBS_SCHEMA_HASH)

    def choose(task, edges, cloud):
        require_guarded(task, edges, cloud)
        feats = {p.layer: p.feat(task.arrival) for p in list(edges) + [cloud]}
        state = scenario_obs_state(scenario, state_model, task.arrival)
        progress = task.arrival / (C.SIM_HOURS * 3600.0)
        obs = build_obs_vector_v103f(task, feats, state=state, mask_tf=mask_tf,
                                     progress=progress, scenario=scenario)
        mask = final_mask(task, scenario=scenario, state=state)
        if not mask.any():
            # PPO 在 mask 全 False 时不得继续采样；由 runner 记录 unserved/rejected
            return None
        action, _ = model.predict(obs, action_masks=mask, deterministic=True)
        idx = int(action)
        if not bool(mask[idx]):
            raise RuntimeError(f"PPO 选择非法动作 {idx}；mask={mask.tolist()}")
        return LAYERS[idx]
    choose.policy_context_name = "PPO"
    _tag_trusted_impl("PPO", choose, source="factory")
    return choose


def make_dqn_policy_v103f(model, scenario="E4", state_model=None, mask_tf=False):
    """DQN 26D 评估策略：直接调用 q_net 并对 Q 值应用 final_mask（不依赖 env）。"""
    import torch as th

    def choose(task, edges, cloud):
        require_guarded(task, edges, cloud)
        feats = {p.layer: p.feat(task.arrival) for p in list(edges) + [cloud]}
        state = scenario_obs_state(scenario, state_model, task.arrival)
        progress = task.arrival / (C.SIM_HOURS * 3600.0)
        obs = build_obs_vector_v103f(task, feats, state=state, mask_tf=mask_tf,
                                     progress=progress, scenario=scenario)
        mask = final_mask(task, scenario=scenario, state=state)
        if not mask.any():
            return None
        qnet = getattr(model, "q_net", None)
        if qnet is None and hasattr(model, "policy"):
            qnet = getattr(model.policy, "q_net", None)
        if qnet is None:
            raise TypeError("DQN policy requires model.q_net or model.policy.q_net")
        dev = getattr(model, "device", "cpu")
        with th.no_grad():
            obs_t = th.as_tensor(np.asarray(obs, dtype=np.float32)[None, :],
                                 device=dev, dtype=th.float32)
            q = qnet(obs_t)
            m = th.as_tensor(mask, device=q.device, dtype=th.bool).unsqueeze(0)
            q = q.masked_fill(~m, float("-inf"))
            idx = int(q.argmax(dim=1).item())
        if not bool(mask[idx]):
            raise RuntimeError("DQN 选择非法动作")
        return LAYERS[idx]
    choose.policy_context_name = "DQN"
    _tag_trusted_impl("DQN", choose, source="factory")
    return choose
