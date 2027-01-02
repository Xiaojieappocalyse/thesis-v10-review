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
from business_mask import final_mask, legal_actions, physical_mask, business_mask
from load_state_model import RunStateModel
from generator import generate
from gym_env_v103f import EdgeOffloadEnvV103F
from policy_context import TRUSTED_POLICIES, guard_decision, resolve_policy_context
from policies_v103f import make_policies_v103f, make_b3_policies_v103f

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


def _canonical_json_sha256(payload):
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _detached_snapshot(payload):
    """返回纯 JSON 标量的 detached 深拷贝，杜绝持有 state_model/对象内部引用。"""
    return json.loads(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                 separators=(",", ":"), default=str))


def _task_physical_key(t):
    """任务物理属性（不含 zone/cloud_allowed/edge_allowed 业务约束字段）。"""
    return _task_key(t, include_business=False)


def tasks_physical_hash(tasks):
    return _canonical_json_sha256([_task_physical_key(t) for t in tasks])


def _canonical_json_bytes(payload):
    return json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=str).encode("utf-8")


class TaskPhysicalLedger:
    """任务物理字段的逐字段缓存账本（Day4-PERF 方案 B）。

    - 初始化时按序缓存全部任务的 13 个物理字段键，并构造与
      tasks_physical_hash(arrivals) 规范化 JSON SHA256 逐字节等价的流式摘要；
    - 每次 digest() 逐字段比对当前任务列表（含未处理任务）的全部物理键与缓存键，
      同时核对列表长度与顺序；全部一致才复用缓存摘要，任一变化立即重建缓存与摘要；
    - 不持有或暴露策略可见引用，仅保存私有任务列表引用用于比对；
    - 缓存失效计数 rebuild_count 供负向测试验证不存在陈旧摘要。
    """

    def __init__(self, arrivals):
        self._arrivals = arrivals
        self._keys = []
        self._hasher = None
        self._digest = ""
        self.rebuild_count = 0
        self.compare_count = 0
        self._rebuild()

    def _rebuild(self):
        self._keys = [_task_physical_key(t) for t in self._arrivals]
        hasher = hashlib.sha256(b"[")
        for i, key in enumerate(self._keys):
            if i:
                hasher.update(b",")
            hasher.update(_canonical_json_bytes(key))
        self._hasher = hasher
        self._digest = self._finalize()
        self.rebuild_count += 1

    def _finalize(self):
        hasher = self._hasher.copy()
        hasher.update(b"]")
        return hasher.hexdigest()

    def digest(self):
        self.compare_count += 1
        arrivals = self._arrivals
        keys = self._keys
        if len(arrivals) != len(keys):
            self._rebuild()
            return self._digest
        for task, key in zip(arrivals, keys):
            if _task_physical_key(task) != key:
                self._rebuild()
                return self._digest
        return self._digest


def physical_state_snapshot(env, obs=None):
    """Gym v103f 环境的完整物理状态快照（不含业务 mask / 观测 dim26）。

    覆盖：任务流物理属性、状态时间线、任务指针、各层节点可用时刻、所有槽位预约链、
    完成事件堆、np_random 状态以及观测 1–25 维。
    """
    snap = {
        "seed0": int(env.seed0),
        "task_index": int(getattr(env, "i", 0)),
        "tasks_physical_sha256": tasks_physical_hash(env.tasks),
        "state_model_sha256": state_hash(getattr(env, "state_model", None)),
        "edge_avail": [[round(float(x), 9) for x in a] for a in env.edge_avail],
        "cloud_avail": [round(float(x), 9) for x in env.cloud_avail],
        "chains_triples": {
            layer: [[[round(float(v), 9) for v in tr] for tr in ch.triples]
                    for ch in chs]
            for layer, chs in env.chains.items()
        },
        "events_heap": [
            [round(float(v), 9) if isinstance(v, (int, float, np.floating)) else v
             for v in ev]
            for ev in getattr(env, "_events", [])
        ],
    }
    np_rng = getattr(env, "_np_random", None)
    if np_rng is not None:
        snap["rng_state"] = str(np_rng.bit_generator.state)
    if obs is not None:
        snap["obs_1_25"] = [round(float(x), 6) for x in obs[:25]]
    return _detached_snapshot(snap)


def physical_state_hash(env, obs=None):
    return _canonical_json_sha256(physical_state_snapshot(env, obs))


def runner_physical_state_snapshot(pools, arrivals, t, ai,
                                   state_model=None, scenario=None, task=None,
                                   task_ledger=None):
    """事件 runner 的完整物理状态快照（Day4-PERF：摘要化 out + 缓存任务物理账本）。

    覆盖：实时任务流物理哈希（逐字段比对全部任务并按需失效，涵盖尚未处理的任务）、
    外生状态模型时间线哈希与当前状态、时间/到达索引、三个池的 slots/busy/pending 与
    out_count/out_sha256（与旧版全量 out 列表的规范化摘要逐字节等价）、当前任务物理属性哈希。
    """
    tasks_phys = (task_ledger.digest() if task_ledger is not None
                  else tasks_physical_hash(arrivals))
    snap = {
        "tasks_physical_sha256": tasks_phys,
        "state_model_sha256": state_hash(state_model),
        "time": round(float(t), 9),
        "arrival_index": int(ai),
        "pools": {
            p.layer: {
                "slots": int(p.slots),
                "busy": [[round(float(e), 9), int(tid), int(task_.tid)]
                         for e, tid, task_ in p.busy],
                "pending": [int(task_.tid) for task_ in p.pending],
                "out_count": p.out.out_count,
                "out_sha256": p.out.out_digest(),
            }
            for p in pools
        },
    }
    if state_model is not None and scenario is not None and task is not None:
        st = scenario_obs_state(scenario, state_model, task.arrival)
        snap["state_model_current"] = {
            "t": round(float(st.t), 9),
            "load_index": round(float(st.load_index), 9),
            "grid_load_level": st.grid_load_level,
            "fault_state": st.fault_state,
            "state": st.state,
        }
        snap["task_physical_sha256"] = _canonical_json_sha256(_task_physical_key(task))
    return _detached_snapshot(snap)


def runner_physical_state_hash(pools, arrivals, t, ai,
                               state_model=None, scenario=None, task=None,
                               task_ledger=None):
    """事件 runner 完整物理状态哈希（与 runner_physical_state_snapshot 同源）。"""
    return _canonical_json_sha256(runner_physical_state_snapshot(
        pools, arrivals, t, ai, state_model=state_model,
        scenario=scenario, task=task, task_ledger=task_ledger))


def _assert_policy_call_purity(pre_snap, pre_hash, post_policy_snap,
                               post_policy_hash, policy_name, task, scenario,
                               cause=None):
    """策略 callable 调用前后物理状态必须一致；异常退出路径同样适用。

    检测到变化时抛 AssertionError（含策略身份、task_id、stage=policy_call），
    并把策略原始异常作为异常链保留；未变化时由调用方继续或原样重抛原异常。
    """
    if pre_hash != post_policy_hash or pre_snap != post_policy_snap:
        msg = (
            f"policy mutated physical environment: policy={policy_name!r}, "
            f"task_id={task.tid}, stage=policy_call, scenario={scenario}, "
            f"pre_state_hash={pre_hash[:16]}, "
            f"post_policy_state_hash={post_policy_hash[:16]}")
        if cause is not None:
            msg += f", policy_exception={type(cause).__name__}: {cause}"
        raise AssertionError(msg) from cause


def _env_physical_initial(env, obs):
    return physical_state_snapshot(env, obs)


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


def intervention_audit(env_e4, env_neu, state_model):
    """D4 P0-3：干预边界审计（干预前共同条件/干预变量/之后允许差异）。"""
    obs_e4, _ = env_e4.reset()
    obs_neu, _ = env_neu.reset()
    audit = pair_audit(env_e4, env_neu, state_model, obs_e4, obs_neu)
    t0 = env_e4.tasks[0]
    m4 = env_e4.action_masks()
    mn = env_neu.action_masks()
    audit["physical_mask_equal"] = bool(
        np.array_equal(physical_mask(t0), physical_mask(env_neu.tasks[0])))
    # 初始 mask 应与 final_mask 公式一致；两臂差异不得来自 physical_mask
    st4 = scenario_obs_state("E4", env_e4.state_model, t0.arrival)
    stn = scenario_obs_state("E4-neutral", env_neu.state_model, t0.arrival)
    expected4 = final_mask(t0, scenario="E4", state=st4)
    expectedn = final_mask(env_neu.tasks[0], scenario="E4-neutral", state=stn)
    audit["mask_formula_match"] = bool(np.array_equal(m4, expected4) and np.array_equal(mn, expectedn))
    diff = m4 ^ mn
    # 两臂业务差异允许的位：cloud/edge 业务位；物理位不得成为差异来源
    business_diff = business_mask(t0, "E4") ^ business_mask(env_neu.tasks[0], "E4-neutral")
    audit["mask_diff_only_business"] = bool(np.array_equal(diff, diff & business_diff))
    audit["obs_dim26_e4_neu"] = (float(obs_e4[25]), float(obs_neu[25]))
    # B4：probe 前后完整物理状态快照与哈希
    pre_e4 = physical_state_snapshot(env_e4, obs_e4)
    pre_neu = physical_state_snapshot(env_neu, obs_neu)
    audit["pre_state_snapshot"] = pre_e4
    audit["pre_state_hash"] = _canonical_json_sha256(pre_e4)
    audit["pre_state_neu_hash"] = _canonical_json_sha256(pre_neu)
    audit["pre_state_equal"] = (pre_e4 == pre_neu)
    # 同一合法动作下 reward/执行/下一状态 1–25 应一致（业务差异之外规则一致）
    legal_both = [i for i in range(4) if bool(m4[i]) and bool(mn[i])]
    if legal_both:
        a = int(legal_both[0])
        o4, r4, _te4, _tr4, i4 = env_e4.step(a)
        on, rn, _ten, _trn, in_ = env_neu.step(a)
        post_e4 = physical_state_snapshot(env_e4, o4)
        post_neu = physical_state_snapshot(env_neu, on)
        audit["post_state_snapshot"] = post_e4
        audit["post_state_hash"] = _canonical_json_sha256(post_e4)
        audit["post_state_neu_hash"] = _canonical_json_sha256(post_neu)
        audit["post_state_equal"] = (post_e4 == post_neu)
        audit.update({
            "probe_action": a,
            "probe_reward_equal": bool(abs(float(r4) - float(rn)) < 1e-12),
            "probe_executed_equal": int(i4["executed_action"]) == int(in_["executed_action"]),
            "probe_next_obs_1_25_equal": bool(np.allclose(o4[:25], on[:25])),
        })
    # B4：连续多步共同合法动作轨迹 probe，弥补单次动作 probe 覆盖不足
    env_e4.reset(); env_neu.reset()
    traj_steps = []
    prev_e4 = physical_state_snapshot(env_e4)
    prev_neu = physical_state_snapshot(env_neu)
    for step in range(min(20, len(env_e4.tasks))):
        cm4, cmn = env_e4.action_masks(), env_neu.action_masks()
        common = [i for i in range(4) if bool(cm4[i]) and bool(cmn[i])]
        if not common:
            break
        a = int(common[0])
        o4, r4, _te4, _tr4, i4 = env_e4.step(a)
        on, rn, _ten, _trn, in_ = env_neu.step(a)
        post4 = physical_state_snapshot(env_e4, o4)
        postn = physical_state_snapshot(env_neu, on)
        traj_steps.append({
            "step": step, "action": a,
            "pre_hash_equal": prev_e4 == prev_neu,
            "post_hash_equal": post4 == postn,
            "reward_equal": bool(abs(float(r4) - float(rn)) < 1e-12),
            "executed_equal": int(i4["executed_action"]) == int(in_["executed_action"]),
        })
        prev_e4, prev_neu = post4, postn
    audit["trajectory_probe"] = {
        "steps_checked": len(traj_steps),
        "all_equal": bool(traj_steps) and all(
            s["pre_hash_equal"] and s["post_hash_equal"]
            and s["reward_equal"] and s["executed_equal"] for s in traj_steps),
        "steps": traj_steps,
    }
    # 恢复初始状态，便于后续实验
    env_e4.reset(); env_neu.reset()
    return audit


def assert_intervention_boundary(audit):
    if audit.get("tasks_e4_sha256") != audit.get("tasks_neu_sha256"):
        raise AssertionError("intervention: tasks differ")
    if audit.get("initial_e4") != audit.get("initial_neu"):
        raise AssertionError("intervention: initial physical state differs")
    if not audit.get("obs_1_25_equal"):
        raise AssertionError("intervention: obs 1-25 differ")
    if not audit.get("physical_mask_equal"):
        raise AssertionError("intervention: physical mask differs")
    if not audit.get("mask_formula_match"):
        raise AssertionError("intervention: env masks do not match final_mask formula")
    if not audit.get("mask_diff_only_business"):
        raise AssertionError("intervention: mask diff is not only business mask")
    if not audit.get("pre_state_equal") or audit.get("pre_state_hash") != audit.get("pre_state_neu_hash"):
        raise AssertionError("intervention: pre physical state differs")
    if not audit.get("post_state_equal") or audit.get("post_state_hash") != audit.get("post_state_neu_hash"):
        raise AssertionError("intervention: post physical state differs")
    for k in ("probe_reward_equal", "probe_executed_equal", "probe_next_obs_1_25_equal"):
        if k in audit and not audit[k]:
            raise AssertionError(f"intervention: same-action probe mismatch: {k}")
    tp = audit.get("trajectory_probe")
    if tp is not None and tp.get("steps_checked", 0) > 0 and not tp.get("all_equal"):
        raise AssertionError("intervention: multi-step trajectory probe mismatch")
    return True


def policy_path_audit(tasks, policies_e4, policies_neu, state_model,
                      state_model_neu=None):
    """D4 P0-3 / P0-2 follow-up：覆盖多类策略的实际执行路径审计。

    明确区分策略调用阶段与动作执行阶段的状态边界：
    1. 首次业务 mask 差异之前，两臂每事件 pre-policy 状态必须一致；
    2. 每臂每事件策略调用前后（pre-policy / post-policy）必须一致，两臂 post-policy 在
       首次差异前也必须一致；
    3. 首次业务 mask 差异前，两臂动作执行后的物理状态（post-action）也必须一致；
    4. 首次差异后，仅当两臂执行相同动作时比较对应 post-action 状态；比较前必须先确认
       两臂 pre-policy 状态一致，若动作前已分歧则立即报告差异，不把相同动作解释为合法结果；
    5. physical mask XOR 必须为零；
    6. mask 差异必须完全落在 business mask XOR 允许范围内。
    """
    ordered = sorted(tasks, key=lambda x: (x.arrival, x.tid))
    policy_keys = ("pre_state_hash", "pre_state_snapshot",
                   "post_policy_state_hash", "post_policy_state_snapshot")
    post_keys = ("post_state_hash", "post_state_snapshot")
    summary = {}
    for name in sorted(policies_e4):
        if name not in policies_neu:
            raise KeyError(f"missing neutral policy: {name}")
        _, _, ev4 = run_policy_v103f(ordered, policies_e4[name], scenario="E4",
                                     state_model=state_model, policy_name=name, seed=1)
        _, _, evn = run_policy_v103f(ordered, policies_neu[name], scenario="E4-neutral",
                                     state_model=(state_model_neu if state_model_neu is not None
                                                  else state_model),
                                     policy_name=name, seed=1)
        if len(ev4) != len(evn) or len(ev4) != len(ordered):
            raise AssertionError(f"{name}: event count mismatch")
        first_diff = None
        physical_mask_ok = True
        mask_diff_ok = True
        prefix_ok = True
        prefix_hash_ok = True
        policy_purity_ok = True
        post_action_hash_ok = True
        prefix_events_checked = 0
        hash_checked_events = 0
        for i, (a, b, task) in enumerate(zip(ev4, evn, ordered)):
            ma = np.asarray(a["action_mask"], dtype=bool)
            mb = np.asarray(b["action_mask"], dtype=bool)
            biz = business_mask(task, "E4") ^ business_mask(task, "E4-neutral")
            phys_xor = physical_mask(task, "E4") ^ physical_mask(task, "E4-neutral")
            if np.any(phys_xor):
                physical_mask_ok = False
            if np.any((ma ^ mb) & ~biz):
                mask_diff_ok = False
            if not np.array_equal(ma, mb) and first_diff is None:
                first_diff = i
            # 每臂每事件：environment_state_hash == pre_state_hash，
            # 且策略调用前后（pre-policy / post-policy）快照与哈希必须一致
            for ev in (a, b):
                if (ev.get("environment_state_hash") != ev.get("pre_state_hash")
                        or ev.get("pre_state_hash") != ev.get("post_policy_state_hash")
                        or ev.get("pre_state_snapshot") != ev.get("post_policy_state_snapshot")):
                    policy_purity_ok = False
            if first_diff is None:
                # 规则 1/2/3：首次业务 mask 差异前，pre-policy / post-policy / post-action 全一致
                prefix_events_checked += 1
                for key in ("requested_action", "executed_action",
                            "forced_fallback", "unserved"):
                    if a[key] != b[key]:
                        prefix_ok = False
                for key in policy_keys + post_keys:
                    if a.get(key) != b.get(key):
                        prefix_hash_ok = False
            else:
                # 规则 4：首次差异后，仅同动作事件比较 post-action，且先报告 pre-action 分歧
                if a["executed_action"] == b["executed_action"]:
                    hash_checked_events += 1
                    if any(a.get(key) != b.get(key) for key in policy_keys):
                        raise AssertionError(
                            f"{name}: post-action comparison attempted after "
                            f"pre-action physical state already diverged "
                            f"(task_id={task.tid}, index={i})")
                    if any(a.get(key) != b.get(key) for key in post_keys):
                        post_action_hash_ok = False
        if not physical_mask_ok:
            raise AssertionError(f"{name}: physical mask XOR is nonzero")
        if not mask_diff_ok:
            raise AssertionError(f"{name}: mask diff outside business bits")
        if not policy_purity_ok:
            raise AssertionError(f"{name}: policy call boundary violated (pre-policy != post-policy)")
        if not prefix_ok:
            raise AssertionError(f"{name}: policy events diverge before first mask diff")
        if not prefix_hash_ok:
            raise AssertionError(
                f"{name}: physical state hash diverges before first mask diff")
        if not post_action_hash_ok:
            raise AssertionError(
                f"{name}: post-action physical state mismatch on identical executed action")
        if first_diff is None:
            raise AssertionError(f"{name}: no business mask diff found in paired tasks")
        summary[name] = {"first_mask_diff_index": first_diff,
                         "first_mask_diff_task_id": ordered[first_diff].tid,
                         "prefix_equal": prefix_ok,
                         "pre_post_hash_prefix_equal": prefix_hash_ok,
                         "prefix_events_checked": prefix_events_checked,
                         "hash_checked_events": hash_checked_events,
                         "physical_mask_xor_zero": physical_mask_ok,
                         "policy_purity_ok": policy_purity_ok,
                         "post_action_hash_ok": post_action_hash_ok,
                         "mask_diff_only_business": mask_diff_ok,
                         "events": len(ev4)}
    return summary


def _event_record(task, t, policy_name, scenario, mask, requested, executed,
                  forced_fallback, rejection_reason, unserved, state,
                  seed=0, episode_id=0, simulation_step=0,
                  pre_state_snapshot=None, pre_state_hash="",
                  post_policy_state_snapshot=None, post_policy_state_hash="",
                  post_state_snapshot=None, post_state_hash=""):
    """事件字段语义（P0-2 follow-up）：

    - pre_state_snapshot / pre_state_hash：策略 callable 执行前完整物理状态；
    - post_policy_state_snapshot / post_policy_state_hash：策略返回后、动作执行前；
    - post_state_snapshot / post_state_hash：动作执行后；
    - environment_state_hash == pre_state_hash。
    """
    return {
        "task_id": task.tid, "seed": int(seed), "episode_id": int(episode_id),
        "simulation_step": int(simulation_step),
        "seed_task_arrival": getattr(task, "arrival", None),
        "scenario": scenario, "policy": policy_name,
        "mask_source": "final_mask",
        "requested_action": requested,
        "executed_action": executed,
        "forced_fallback": bool(forced_fallback),
        "rejection_reason": rejection_reason,
        "fallback_reason_code": rejection_reason if forced_fallback else "",
        "unserved": bool(unserved),
        "action_mask": [bool(x) for x in mask],
        "environment_state_hash": pre_state_hash,
        "pre_state_snapshot": pre_state_snapshot,
        "pre_state_hash": pre_state_hash,
        "post_policy_state_snapshot": post_policy_state_snapshot,
        "post_policy_state_hash": post_policy_state_hash,
        "post_state_snapshot": post_state_snapshot,
        "post_state_hash": post_state_hash,
        "grid_load_level": state.grid_load_level,
        "fault_state": state.fault_state,
    }


def run_policy_v103f(tasks, choose_layer, scenario="E4", state_model=None,
                     queue_order="fifo", load_view=None, policy_name="rule",
                     collect_events=True, seed=0, episode_id=0):
    """事件仿真 v103f：每任务用 final_mask 校验；返回 (records, util, events)。"""
    if scenario in ("E3", "E4", "E4-neutral") and state_model is None:
        raise ValueError(f"scenario {scenario} requires state_model")
    # 可信策略注册表：身份白名单 + callable 对象登记 + 标签防篡改
    ctx_name = TRUSTED_POLICIES.verify(policy_name, choose_layer)
    edges = [_Pool(k, f"edge{i+1}") for i, k in enumerate(C.EDGE_SLOTS)]
    cloud = _Pool(C.CLOUD_SLOTS, "cloud")
    pools = edges + [cloud]
    local_out = []
    events = []
    arrivals = sorted(tasks, key=lambda x: (x.arrival, x.tid))
    task_ledger = TaskPhysicalLedger(arrivals)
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
            # D4 P0-1/P0-B：所有策略经统一 PolicyContext 快照读取；身份由 runner 绑定
            g_task, g_edges, g_cloud = guard_decision(ctx_name, task, e_objs, c_obj, now=task.arrival)
            # P0-2 follow-up：阶段 1 —— 策略 callable 调用前采集完整物理状态（detached 副本）
            pre_snap = runner_physical_state_snapshot(
                pools, arrivals, t, ai - 1, state_model=state_model,
                scenario=scenario, task=task, task_ledger=task_ledger)
            pre_hash = _canonical_json_sha256(pre_snap)
            # 阶段 2 —— 执行策略；正常返回与异常退出都必须经过阶段 3/4 检查
            try:
                requested = choose_layer(g_task, g_edges, g_cloud)
            except BaseException as exc:
                post_policy_snap = runner_physical_state_snapshot(
                    pools, arrivals, t, ai - 1, state_model=state_model,
                    scenario=scenario, task=task, task_ledger=task_ledger)
                post_policy_hash = _canonical_json_sha256(post_policy_snap)
                _assert_policy_call_purity(
                    pre_snap, pre_hash, post_policy_snap, post_policy_hash,
                    policy_name, task, scenario, cause=exc)
                raise  # 未篡改时原样传播原始策略异常，不误报为状态篡改
            # 阶段 3 —— 策略返回后、动作执行前再次采集
            post_policy_snap = runner_physical_state_snapshot(
                pools, arrivals, t, ai - 1, state_model=state_model,
                scenario=scenario, task=task, task_ledger=task_ledger)
            post_policy_hash = _canonical_json_sha256(post_policy_snap)
            # 阶段 4 —— 强制策略调用纯物理状态边界；不一致则立即阻断，不执行动作、不记录事件
            _assert_policy_call_purity(
                pre_snap, pre_hash, post_policy_snap, post_policy_hash,
                policy_name, task, scenario)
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
            pre_ev = None
            if collect_events:
                pre_ev = _event_record(
                    task, t, policy_name, scenario, mask,
                    req_idx, exe_idx, forced_fallback,
                    rejection_reason, unserved, state,
                    seed=seed, episode_id=episode_id,
                    simulation_step=ai - 1,
                    pre_state_snapshot=pre_snap, pre_state_hash=pre_hash,
                    post_policy_state_snapshot=post_policy_snap,
                    post_policy_state_hash=post_policy_hash,
                    post_state_snapshot=pre_snap, post_state_hash=pre_hash)
                events.append(pre_ev)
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
            # 阶段 5 —— 动作执行后采集 post_state
            if pre_ev is not None:
                post_snap = runner_physical_state_snapshot(
                    pools, arrivals, t, ai - 1, state_model=state_model,
                    scenario=scenario, task=task, task_ledger=task_ledger)
                pre_ev["post_state_snapshot"] = post_snap
                pre_ev["post_state_hash"] = _canonical_json_sha256(post_snap)

    out = local_out + [rec for p in pools for rec in p.out]
    out.sort(key=lambda x: x[0].tid)
    util = {f"{p.layer}_util": p.busy_time() / (p.slots * horizon) for p in pools}
    return out, util, events


def build_trusted_policy(policy_name, *, seed=0, scenario="E4", state_model=None):
    """生产内部可信工厂：只按策略身份解析实现，不接受外部 callable。

    返回 (impl, canon_identity)。PPO/DQN 依赖显式训练模型，不能由默认工厂构造。
    """
    canon = resolve_policy_context(policy_name)
    if canon in ("PPO", "DQN"):
        raise ValueError(f"{canon} 需显式传入模型并由评估工厂登记，不能使用默认生产工厂")
    if canon == "B3":
        variant = 2
        if isinstance(policy_name, str) and policy_name.startswith("B3-") \
                and policy_name[3:].isdigit():
            variant = int(policy_name[3:])
        if not 1 <= variant <= 6:
            raise ValueError(f"unknown B3 variant: {policy_name!r}")
        impl = make_b3_policies_v103f(seed=seed, scenario=scenario,
                                      state_model=state_model)[f"B3-{variant}"]
        return impl, canon
    pols = make_policies_v103f(seed=seed, scenario=scenario, state_model=state_model)
    mapping = {"Static": pols["static_rule"], "EDF": pols["edf"],
               "Greedy": pols["greedy_ept"]}
    if canon not in mapping:
        raise ValueError(f"unsupported trusted policy identity: {canon!r}")
    return mapping[canon], canon


def run_policy_by_id(tasks, policy_name, scenario="E4", state_model=None,
                     queue_order="fifo", load_view=None, collect_events=True,
                     seed=0, episode_id=0):
    """生产唯一入口：策略实现由内部可信工厂按 ID 解析；签名不接受任意 callable。"""
    impl, _canon = build_trusted_policy(
        policy_name, seed=seed, scenario=scenario, state_model=state_model)
    return run_policy_v103f(
        tasks, impl, scenario=scenario, state_model=state_model,
        queue_order=queue_order, load_view=load_view, policy_name=policy_name,
        collect_events=collect_events, seed=seed, episode_id=episode_id)
