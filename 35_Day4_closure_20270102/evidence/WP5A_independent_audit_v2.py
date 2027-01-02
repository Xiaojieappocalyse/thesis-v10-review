# -*- coding: utf-8 -*-
"""Day4 独立路径审计 v2（C-04 修复版）。

相对 v1（WP5A_original_independent_audit.py）的唯一实质改动：
1. 移除硬编码 commit 字符串（v1 第 168 行），提交标识必须由 --commit / 环境变量
   AUDIT_COMMIT / 实际 git HEAD 自动解析；无法解析时显式写 UNKNOWN，不伪造。
2. 记录实际被审计源码文件的 SHA-256 与隔离目录路径，绑定审计对象。
3. JSON 结果写 independent_audit_result.json，人类可读摘要写 independent_audit.log，
   不再将两个不同用途文件写成同一内容。
4. 审计逻辑（六类策略、独立重放、负向探针）与 v1 完全一致，未改动验收语义。
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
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
IDENTITY_FILES = ("scenario_runner_v103f.py", "env.py", "policy_context.py",
                  "policies_v103f.py", "business_mask.py")


def resolve_commit(explicit=None, start=SIM):
    """返回 (commit_str, source_str)；严禁硬编码任何具体提交号。"""
    if explicit:
        return explicit.strip(), "cli_or_env"
    cur = Path(start).resolve()
    for cand in (cur, *cur.parents):
        if (cand / ".git").exists():
            try:
                out = subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=str(cand), text=True,
                    stderr=subprocess.DEVNULL).strip()
                if out:
                    return out, f"git_HEAD:{cand}"
            except (OSError, subprocess.CalledProcessError):
                pass
    return "UNKNOWN", "unresolved_no_git_HEAD"


def audit_identity(commit, source, sim_dir=SIM):
    files = {}
    for name in IDENTITY_FILES:
        p = Path(sim_dir) / name
        files[name] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "MISSING"
    return {
        "commit": commit,
        "commit_source": source,
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "audited_sim_dir": str(Path(sim_dir).resolve()),
        "audited_source_sha256": files,
        "script_version": "WP5A_independent_audit_v2",
    }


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
    ap = argparse.ArgumentParser(description="Day4 true-path audit (commit-bound)")
    ap.add_argument("--commit", default=os.environ.get("AUDIT_COMMIT"),
                    help="实际被审计源码的 Git commit；未给时自动读取 git HEAD")
    ap.add_argument("--out-dir", default=str(ROOT),
                    help="输出目录（默认脚本所在目录）")
    ap.add_argument("--sim-dir", default=str(SIM),
                    help="被审计 sim/ 目录（默认脚本同目录 sim/）")
    args = ap.parse_args()

    sim_dir = Path(args.sim_dir)
    sys.path.insert(0, str(sim_dir))
    sys.path.insert(0, str(sim_dir / "tests"))
    commit, source = resolve_commit(args.commit, sim_dir)
    ident = audit_identity(commit, source, sim_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sm = RunStateModel(seed=7)
    tasks = build_tasks()
    dqn = make_dqn(sm, tasks)
    pol4 = build_policies(sm, "E4", dqn)
    poln = build_policies(sm, "E4-neutral", dqn)

    summary = policy_path_audit(tasks, pol4, poln, sm)
    independent = {name: independent_check(tasks, pol4, poln, sm, name)
                   for name in NAMES}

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

    pol_neu_b = build_policies(sm_neu, "E4-neutral", dqn)
    try:
        policy_path_audit(tasks[:1], {"static_rule": pol4["static_rule"]},
                          {"static_rule": pol_neu_b["static_rule"]},
                          sm, state_model_neu=sm_neu)
        prefix_divergence_probe = {"detected": False, "error": ""}
    except AssertionError as exc:
        prefix_divergence_probe = {"detected": True, "error": str(exc)}

    result = {
        "audit_identity": ident,
        "commit": commit,
        "policy_path_audit_summary": summary,
        "independent_replay_check": independent,
        "physical_divergence_negative_probes": divergence_probes,
        "prefix_physical_divergence_probe": prefix_divergence_probe,
    }
    (out_dir / "independent_audit_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "Day4 true-path audit v2 (human-readable summary)",
        f"commit={commit} source={source}",
        f"audited_sim_dir={ident['audited_sim_dir']}",
        "audited_source_sha256=" + json.dumps(ident["audited_source_sha256"], ensure_ascii=False),
    ]
    for name in NAMES:
        s = summary[name]
        lines.append(f"{name}: first_mask_diff_index={s['first_mask_diff_index']} "
                     f"purity={s['policy_purity_ok']} prefix={s['prefix_equal']} "
                     f"post_action={s['post_action_hash_ok']} "
                     f"independent_ok={independent[name]['ok']}")
    lines.append("divergence_probes=" + json.dumps(
        {k: v["detected"] for k, v in divergence_probes.items()}, ensure_ascii=False))
    lines.append("prefix_divergence_detected=" + str(prefix_divergence_probe["detected"]))
    (out_dir / "independent_audit.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
