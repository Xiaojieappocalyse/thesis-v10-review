# -*- coding: utf-8 -*-
"""Day4 独立验收：真实 E4 / E4-neutral 六类策略路径审计（不修改受控源码）。"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SIM = ROOT / "sim"
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(SIM / "tests"))

from business_mask import business_mask, physical_mask
from eval_v103f import make_ppo_policy_v103f, make_dqn_policy_v103f
from generator import Task
from gym_env_v103f import EdgeOffloadEnvV103F
from load_state_model import RunStateModel
from masked_dqn import MaskedDQN
from obs_v103f import OBS_VERSION_V103F, OBS_SCHEMA_HASH
from policies_v103f import make_policies_v103f, make_b3_policies_v103f
from scenario_runner_v103f import (_canonical_json_sha256, policy_path_audit,
                                   run_policy_v103f)
from stable_baselines3.common.vec_env import DummyVecEnv
from test_day4_p0 import _task

NAMES = ("static_rule", "edf", "greedy_ept", "B3-2", "PPO", "DQN")
POLICY_KEYS = ("pre_state_hash", "pre_state_snapshot",
               "post_policy_state_hash", "post_policy_state_snapshot")
POST_KEYS = ("post_state_hash", "post_state_snapshot")


def build_tasks():
    return [
        _task(0, arrival=0.0, local=True, cloud=True, type_key="qa"),
        _task(1, arrival=2.0, local=True, cloud=False),
        _task(2, arrival=4.0, local=True, cloud=False),
        _task(3, arrival=6.0, local=True, cloud=True, type_key="qa"),
    ]


class _DummyPredictor:
    obs_meta = {"obs_version": OBS_VERSION_V103F, "obs_schema_hash": OBS_SCHEMA_HASH}

    def predict(self, obs, action_masks=None, deterministic=True):
        return int(np.flatnonzero(action_masks)[0]), None


def build_policies(sm, scenario, dqn):
    base = make_policies_v103f(seed=7, scenario=scenario, state_model=sm)
    out = {k: base[k] for k in ("static_rule", "edf", "greedy_ept")}
    out["B3-2"] = make_b3_policies_v103f(
        seed=7, scenario=scenario, state_model=sm)["B3-2"]
    out["PPO"] = make_ppo_policy_v103f(
        _DummyPredictor(), scenario=scenario, state_model=sm)
    out["DQN"] = make_dqn_policy_v103f(dqn, scenario=scenario, state_model=sm)
    return out


def make_dqn(sm, tasks):
    env = EdgeOffloadEnvV103F(seed=1, scenario="E4", tasks_override=tasks)
    vec = DummyVecEnv([lambda: env])
    return MaskedDQN("MlpPolicy", vec, buffer_size=64, learning_starts=100,
                     batch_size=4, policy_kwargs=dict(net_arch=[16, 16]),
                     seed=1, verbose=0)


def independent_check(tasks, pol4, poln, sm, name):
    """不调用 policy_path_audit，独立重放两臂并逐条核对规则 1-6。"""
    _, _, ev4 = run_policy_v103f(tasks, pol4[name], scenario="E4",
                                 state_model=sm, policy_name=name, seed=1)
    _, _, evn = run_policy_v103f(tasks, poln[name], scenario="E4-neutral",
                                 state_model=sm, policy_name=name, seed=1)
    assert len(ev4) == len(evn) == len(tasks)
    first_diff = None
    policy_purity_ok = True
    phys_xor_zero = True
    mask_diff_only_business = True
    prefix_events = 0
    prefix_hashes_equal = True
    post_action_checked = 0
    post_action_equal = True
    for i, (a, b, task) in enumerate(zip(ev4, evn, tasks)):
        ma, mb = np.asarray(a["action_mask"], bool), np.asarray(b["action_mask"], bool)
        biz = business_mask(task, "E4") ^ business_mask(task, "E4-neutral")
        phys = physical_mask(task, "E4") ^ physical_mask(task, "E4-neutral")
        if np.any(phys):
            phys_xor_zero = False
        if np.any((ma ^ mb) & ~biz):
            mask_diff_only_business = False
        if not np.array_equal(ma, mb) and first_diff is None:
            first_diff = i
        for ev in (a, b):
            if (ev["environment_state_hash"] != ev["pre_state_hash"]
                    or ev["pre_state_hash"] != _canonical_json_sha256(ev["pre_state_snapshot"])
                    or ev["post_policy_state_hash"] != _canonical_json_sha256(ev["post_policy_state_snapshot"])
                    or ev["post_state_hash"] != _canonical_json_sha256(ev["post_state_snapshot"])
                    or ev["pre_state_hash"] != ev["post_policy_state_hash"]
                    or ev["pre_state_snapshot"] != ev["post_policy_state_snapshot"]):
                policy_purity_ok = False
        if first_diff is None:
            prefix_events += 1
            for key in ("requested_action", "executed_action", "forced_fallback", "unserved"):
                if a[key] != b[key]:
                    prefix_hashes_equal = False
            for key in POLICY_KEYS + POST_KEYS:
                if a.get(key) != b.get(key):
                    prefix_hashes_equal = False
        else:
            if a["executed_action"] == b["executed_action"]:
                post_action_checked += 1
                if any(a.get(k) != b.get(k) for k in POLICY_KEYS):
                    raise AssertionError(f"{name}: diverged pre-action before post-action compare")
                if any(a.get(k) != b.get(k) for k in POST_KEYS):
                    post_action_equal = False
    return {
        "first_diff_index": first_diff,
        "first_diff_task_id": tasks[first_diff].tid if first_diff is not None else None,
        "physical_mask_xor_zero": phys_xor_zero,
        "mask_diff_only_business": mask_diff_only_business,
        "policy_purity_ok": policy_purity_ok,
        "prefix_events": prefix_events,
        "prefix_state_equal": prefix_hashes_equal,
        "post_action_events_checked": post_action_checked,
        "post_action_ok": post_action_equal,
        "ok": all([phys_xor_zero, mask_diff_only_business, policy_purity_ok,
                   prefix_hashes_equal, post_action_equal, first_diff == 1]),
    }


def main():
    sm = RunStateModel(seed=7)
    tasks = build_tasks()
    dqn = make_dqn(sm, tasks)
    pol4 = build_policies(sm, "E4", dqn)
    poln = build_policies(sm, "E4-neutral", dqn)

    summary = policy_path_audit(tasks, pol4, poln, sm)
    independent = {name: independent_check(tasks, pol4, poln, sm, name)
                   for name in NAMES}

    # 负向探针 A：物理状态在首次业务 mask 差异前即分歧（篡改 neutral 臂 state_model 时间线）
    sm_neu = RunStateModel(seed=7)
    s0 = sm_neu._snaps[0]
    sm_neu._snaps[0] = replace(s0, load_index=s0.load_index + 0.3)
    divergence_probes = {}
    for name in ("static_rule", "greedy_ept", "PPO", "DQN"):
        try:
            policy_path_audit(tasks, {name: pol4[name]},
                              {name: build_policies(sm_neu, "E4-neutral", dqn)[name]},
                              sm, state_model_neu=sm_neu)
            divergence_probes[name] = {"detected": False, "error": ""}
        except AssertionError as exc:
            divergence_probes[name] = {"detected": True, "error": str(exc)}

    # 负向探针 B：无首次 mask 差异时，前缀物理哈希分歧必须直接触发规则 1/2/3
    pol_neu_b = build_policies(sm_neu, "E4-neutral", dqn)
    try:
        policy_path_audit(tasks[:1], {"static_rule": pol4["static_rule"]},
                          {"static_rule": pol_neu_b["static_rule"]},
                          sm, state_model_neu=sm_neu)
        prefix_divergence_probe = {"detected": False, "error": ""}
    except AssertionError as exc:
        prefix_divergence_probe = {"detected": True, "error": str(exc)}

    result = {
        "commit": "32f73179b1a08b7b3230c6ef0890d981b7864537",
        "policy_path_audit_summary": summary,
        "independent_replay_check": independent,
        "physical_divergence_negative_probes": divergence_probes,
        "prefix_physical_divergence_probe": prefix_divergence_probe,
    }
    (ROOT / "independent_audit_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
