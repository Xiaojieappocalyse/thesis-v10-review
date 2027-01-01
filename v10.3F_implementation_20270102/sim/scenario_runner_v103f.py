# -*- coding: utf-8 -*-
"""v10.3-F 场景 runner：E4/E4-neutral 配对与事件级 mask 日志（D3-1/D3-3）。

- build_paired_e4_neutral：任务 trace 与状态时间线只生成一次；两个独立 env 副本；
- run_policy_v103f：事件仿真侧统一 final_mask、请求/执行/回退/未服务日志。
"""
import copy
import hashlib
import json
import heapq

import numpy as np

import config as C
from env import _Pool, _PoolView
from obs_view import PoolFeat
from obs_v103f import scenario_obs_state
from business_mask import final_mask, legal_actions
from load_state_model import RunStateModel
from generator import generate
from gym_env_v103f import EdgeOffloadEnvV103F

LAYERS = ("local", "edge1", "edge2", "cloud")


def _task_key(t, include_business=True):
    base = [t.tid, t.type_key, round(float(t.arrival), 9), int(t.data_bytes),
            int(t.input_tokens), int(t.output_tokens), round(float(t.deadline), 9),
            t.level, bool(t.local_rule_ok), round(float(t.tf1), 9),
            round(float(t.tf2), 9), round(float(t.cloud_net), 9),
            None if t.output_est is None else round(float(t.output_est), 9)]
    if include_business:
        base += [t.zone, t.cloud_allowed, list(t.edge_allowed)]
    return base


def tasks_hash(tasks, include_business=True):
    payload = [_task_key(t, include_business) for t in tasks]
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def state_hash(state_model):
    if state_model is None:
        return None
    payload = [(round(s.t, 9), round(s.load_index, 9), s.grid_load_level,
                s.fault_state, s.state) for s in state_model.snapshots]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()


def _env_physical_initial(env, obs):
    # 比较两臂初始环境物理状态（不含观测 dim26 / 业务 mask 差异）
    return {
        "seed0": env.seed0,
        "edge_avail": [list(map(float, a)) for a in env.edge_avail],
        "cloud_avail": [float(x) for x in env.cloud_avail],
        "n_tasks": len(env.tasks),
        "chains_initial_len": {k: [len(ch.triples) for ch in v] for k, v in env.chains.items()},
        "obs_1_25": [round(float(x), 6) for x in obs[:25]],
    }


def pair_audit(env_e4, env_neu, state_model, obs_e4=None, obs_neu=None):
    if obs_e4 is None:
        obs_e4 = env_e4._obs()
    if obs_neu is None:
        obs_neu = env_neu._obs()
    return {
        "tasks_e4_sha256": tasks_hash(env_e4.tasks, include_business=True),
        "tasks_neu_sha256": tasks_hash(env_neu.tasks, include_business=True),
        "state_sha256": state_hash(state_model),
        "initial_e4": _env_physical_initial(env_e4, obs_e4),
        "initial_neu": _env_physical_initial(env_neu, obs_neu),
        "obs_1_25_equal": bool(np.allclose(obs_e4[:25], obs_neu[:25])),
        "independent_lists": env_e4.tasks is not env_neu.tasks,
    }


def make_paired_e4_neutral(seed=42, load_mult=1.0, burst_mult=1.0,
                           state_model=None, tasks=None):
    """返回 (env_e4, env_neutral, audit)。任务/状态只生成一次；两臂独立 env 副本。"""
    if state_model is None:
        state_model = RunStateModel(seed=seed)
    if tasks is None:
        tasks = generate(seed * 1000, load_mult=load_mult, burst_mult=burst_mult,
                         scenario="E4", state_model=state_model)
    tasks_e4 = copy.deepcopy(tasks)
    tasks_neu = copy.deepcopy(tasks)
    env_e4 = EdgeOffloadEnvV103F(seed=seed, load_mult=load_mult, burst_mult=burst_mult,
                                 scenario="E4", state_model=state_model,
                                 tasks_override=tasks_e4)
    env_neu = EdgeOffloadEnvV103F(seed=seed, load_mult=load_mult, burst_mult=burst_mult,
                                  scenario="E4-neutral", state_model=copy.deepcopy(state_model),
                                  tasks_override=tasks_neu)
    obs_e4, _ = env_e4.reset()
    obs_neu, _ = env_neu.reset()
    audit = pair_audit(env_e4, env_neu, state_model, obs_e4, obs_neu)
    return env_e4, env_neu, audit


def assert_pair_contract(env_e4, env_neu, audit):
    """基础配对契约检查；篡改任一任务/状态/初态应失败。"""
    if audit["tasks_e4_sha256"] != audit["tasks_neu_sha256"]:
        raise AssertionError("E4/E4-neutral tasks hash mismatch")
    if audit["initial_e4"] != audit["initial_neu"]:
        raise AssertionError("E4/E4-neutral initial physical state mismatch")
    if not audit["obs_1_25_equal"]:
        raise AssertionError("obs 1-25 differ between E4/E4-neutral")
    if not audit["independent_lists"]:
        raise AssertionError("E4/E4-neutral share task list object")
    if len(env_e4.tasks) != len(env_neu.tasks):
        raise AssertionError("task count mismatch")
    return True


def _event_record(task, t, policy_name, scenario, mask, requested, executed,
                  forced_fallback, rejection_reason, unserved, state):
    return {
        "task_id": task.tid, "seed_task_arrival": getattr(task, "arrival", None),
        "scenario": scenario, "policy": policy_name,
        "requested_action": requested,
        "executed_action": executed,
        "forced_fallback": bool(forced_fallback),
        "rejection_reason": rejection_reason,
        "unserved": bool(unserved),
        "action_mask": [bool(x) for x in mask],
        "grid_load_level": state.grid_load_level,
        "fault_state": state.fault_state,
    }


def run_policy_v103f(tasks, choose_layer, scenario="E4", state_model=None,
                     queue_order="fifo", load_view=None, policy_name="rule",
                     collect_events=True):
    """事件仿真 v103f：每任务用 final_mask 校验；返回 (records, util, events)。"""
    if scenario in ("E3", "E4", "E4-neutral") and state_model is None:
        raise ValueError(f"scenario {scenario} requires state_model")
    edges = [_Pool(k, f"edge{i+1}") for i, k in enumerate(C.EDGE_SLOTS)]
    cloud = _Pool(C.CLOUD_SLOTS, "cloud")
    pools = edges + [cloud]
    local_out = []
    events = []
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
            p.dispatch(t, queue_order)
        if load_view is not None:
            load_view.record(t, {p.layer: p.feat(t) for p in pools})
        while ai < n and arrivals[ai].arrival <= t:
            task = arrivals[ai]
            ai += 1
            if load_view is not None:
                load_view.record(t, {p.layer: p.feat(t) for p in pools})
                view = load_view.query(t)
                e_objs = [_PoolView(p, view.get(p.layer, PoolFeat(0.0, 0.0, 0.0)), t) for p in edges]
                c_obj = _PoolView(cloud, view.get("cloud", PoolFeat(0.0, 0.0, 0.0)), t)
            else:
                e_objs, c_obj = edges, cloud
            state = scenario_obs_state(scenario, state_model, task.arrival)
            mask = final_mask(task, scenario=scenario, state=state)
            legal = legal_actions(mask)
            legal_names = [LAYERS[i] for i in legal]
            requested = choose_layer(task, e_objs, c_obj)
            forced_fallback = False
            rejection_reason = ""
            unserved = False
            if requested is None or requested not in legal_names:
                rejection_reason = "illegal_requested_action" if requested is not None else "policy_returned_none"
                if legal_names:
                    executed = legal_names[0]
                    forced_fallback = True
                else:
                    executed = None
                    unserved = True
                    rejection_reason = "no_legal_action"
            else:
                executed = requested
            req_idx = LAYERS.index(requested) if requested in LAYERS else -1
            exe_idx = LAYERS.index(executed) if executed in LAYERS else -1
            if collect_events:
                events.append(_event_record(task, t, policy_name, scenario, mask,
                                            req_idx, exe_idx, forced_fallback,
                                            rejection_reason, unserved, state))
            if unserved:
                continue
            if executed == "local":
                local_out.append((task, "local", task.arrival, task.arrival + C.LOCAL_RULE_LATENCY))
            elif executed == "edge1":
                edges[0].offer(task, t, queue_order)
            elif executed == "edge2":
                edges[1].offer(task, t, queue_order)
            else:
                cloud.offer(task, t, queue_order)

    out = local_out + [rec for p in pools for rec in p.out]
    out.sort(key=lambda x: x[0].tid)
    util = {f"{p.layer}_util": p.busy_time() / (p.slots * horizon) for p in pools}
    return out, util, events
