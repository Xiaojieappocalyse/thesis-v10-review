# -*- coding: utf-8 -*-
"""Day4 独立路径审计 v3（C-04 完全修复版）。

相对 v2 的关键修复（按独立审查意见）：
1. 顶层只导入标准库；所有目标 sim 模块在 main() 解析 --sim-dir 之后动态导入，
   彻底避免“先导入、后解析目标目录”导致审计对象与执行对象不一致。
2. 校验实际导入模块 __file__ 必须位于指定 sim_dir 内；否则立即失败。
3. 记录全部从 sim_dir 导入的模块路径与 SHA-256，而非仅 5 个文件。
4. --commit 不再只是标签：通过 --repo 提供的 Git 仓库，以
   git ls-tree/git cat-file 对 sim_dir 全部文件与 <commit> 中受控 sim/ 树逐字节比对；
   绑定失败时直接中止（fail-fast），不运行审计、不产出正式结果文件。
5. 保存完整运行记录（独立 JSON 与可读日志），审计逻辑与 v1/v2 保持一致。
"""
import argparse
import datetime
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

SIM_PREFIX = "v10.3F_implementation_20270102/sim/"
REQUIRED_MODULES = (
    "business_mask", "env", "eval_v103f", "generator", "gym_env_v103f",
    "load_state_model", "masked_dqn", "obs_v103f", "policies_v103f",
    "scenario_runner_v103f", "policy_context", "config",
)
NAMES = ("static_rule", "edf", "greedy_ept", "B3-2", "PPO", "DQN")
POLICY_KEYS = ("pre_state_hash", "pre_state_snapshot",
               "post_policy_state_hash", "post_policy_state_snapshot")
POST_KEYS = ("post_state_hash", "post_state_snapshot")


def resolve_commit(explicit=None, start=None):
    """仅作为辅助来源；正式绑定必须通过 verify_commit_binding 逐字节校验。"""
    if explicit:
        return explicit.strip(), "cli_or_env"
    if start is not None:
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


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_commit_binding(commit, sim_dir, repo):
    """用 Git tree/blob 逐字节证明 sim_dir 与目标 commit 的受控 sim/ 树一致。"""
    if not commit or commit == "UNKNOWN" or not repo:
        return {"verified": False, "reason": "missing_commit_or_repo",
                "commit": commit, "repo": str(repo) if repo else None}
    if not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        return {"verified": False, "reason": "invalid_commit_format", "commit": commit}
    try:
        raw = subprocess.check_output(["git", "ls-tree", "-r", "-z", commit],
                                      cwd=str(repo), stderr=subprocess.STDOUT)
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"verified": False, "reason": f"git_ls_tree_failed:{exc}", "commit": commit}
    expected = {}
    for rec in raw.split(b"\0"):
        if not rec:
            continue
        meta, path = rec.split(b"\t", 1)
        bits = meta.decode().split()
        p = path.decode("utf-8")
        if bits[1] == "blob" and p.startswith(SIM_PREFIX):
            expected[p[len(SIM_PREFIX):]] = bits[2]
    sim_dir = Path(sim_dir).resolve()
    actual = {}
    for p in sorted(sim_dir.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
            actual[p.relative_to(sim_dir).as_posix()] = p
    mismatch = []
    for rel, p in actual.items():
        oid = expected.get(rel)
        if oid is None:
            mismatch.append({"file": rel, "reason": "not_in_commit_tree"})
            continue
        try:
            blob = subprocess.check_output(["git", "cat-file", "blob", oid], cwd=str(repo))
        except (OSError, subprocess.CalledProcessError) as exc:
            mismatch.append({"file": rel, "reason": f"cat_file_failed:{exc}"})
            continue
        if blob != p.read_bytes():
            mismatch.append({"file": rel, "reason": "byte_mismatch"})
    missing = sorted(set(expected) - set(actual))
    return {
        "verified": not mismatch and not missing,
        "commit": commit,
        "repo": str(Path(repo).resolve()),
        "tree_prefix": SIM_PREFIX,
        "expected_files": len(expected),
        "actual_files": len(actual),
        "files_compared": len(actual),
        "mismatch": mismatch[:20],
        "missing": missing[:20],
    }


def load_target_modules(sim_dir):
    """在目标目录确定后导入，并验证实际模块路径全部来自该目录。"""
    sim_dir = Path(sim_dir).resolve()
    tests_dir = sim_dir / "tests"
    if not sim_dir.is_dir():
        raise FileNotFoundError(f"sim_dir not found: {sim_dir}")
    for p in [str(tests_dir), str(sim_dir)]:
        if p in sys.path:
            sys.path.remove(p)
    sys.path.insert(0, str(tests_dir))
    sys.path.insert(0, str(sim_dir))
    for name in list(sys.modules):
        mod = sys.modules.get(name)
        f = getattr(mod, "__file__", None) if mod is not None else None
        if f and (Path(f).resolve().is_relative_to(sim_dir) or name == "test_day4_p0"):
            del sys.modules[name]
    mods = {name: importlib.import_module(name) for name in REQUIRED_MODULES}
    test_mod = importlib.import_module("test_day4_p0")
    modules = dict(mods)
    modules["test_day4_p0"] = test_mod
    loaded = {}
    for name, mod in modules.items():
        f = getattr(mod, "__file__", None)
        if not f:
            raise RuntimeError(f"module {name} has no __file__")
        resolved = Path(f).resolve()
        if not resolved.is_relative_to(sim_dir):
            raise RuntimeError(
                f"module {name} loaded from outside target sim_dir: {resolved} vs {sim_dir}")
        loaded[name] = {"path": str(resolved), "sha256": sha256_file(resolved)}
    all_from_sim = {}
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None) if mod is not None else None
        if f:
            resolved = Path(f).resolve()
            if resolved.is_relative_to(sim_dir):
                all_from_sim[name] = {
                    "path": str(resolved),
                    "relative_path": resolved.relative_to(sim_dir).as_posix(),
                    "sha256": sha256_file(resolved),
                }
    return mods, test_mod, {
        "required_modules_loaded": loaded,
        "all_modules_loaded_from_sim_dir": all_from_sim,
        "required_module_count": len(loaded),
        "all_sim_module_count": len(all_from_sim),
        "all_required_paths_inside_target": True,
    }


def main():
    ap = argparse.ArgumentParser(description="Day4 commit-bound true-path audit v3")
    ap.add_argument("--sim-dir", required=True, help="目标受控 sim/ 目录（必须先解析再导入）")
    ap.add_argument("--commit", default=os.environ.get("AUDIT_COMMIT"),
                    help="目标 Git commit；仅在与 --repo 逐字节校验通过后才视为绑定")
    ap.add_argument("--repo", default=None,
                    help="包含目标 commit 的 Git 仓库路径，用于 tree/blob 逐字节校验")
    ap.add_argument("--out-dir", required=True, help="输出目录")
    args = ap.parse_args()

    sim_dir = Path(args.sim_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    commit, commit_source = resolve_commit(args.commit, args.repo)
    binding = verify_commit_binding(commit, sim_dir, args.repo)
    if not binding["verified"]:
        raise SystemExit(
            "ABORT: commit binding verification failed; refusing to run formal audit. "
            + json.dumps({k: binding.get(k) for k in
                          ("verified", "reason", "commit", "repo", "mismatch", "missing")},
                         ensure_ascii=False))
    mods, test_mod, module_evidence = load_target_modules(sim_dir)

    # 以下逻辑与 v1/v2 完全一致，仅将符号来源改为动态加载的 mods
    np = importlib.import_module("numpy")
    business_mask = mods["business_mask"].business_mask
    physical_mask = mods["business_mask"].physical_mask
    make_ppo_policy_v103f = mods["eval_v103f"].make_ppo_policy_v103f
    make_dqn_policy_v103f = mods["eval_v103f"].make_dqn_policy_v103f
    Task = mods["generator"].Task
    EdgeOffloadEnvV103F = mods["gym_env_v103f"].EdgeOffloadEnvV103F
    RunStateModel = mods["load_state_model"].RunStateModel
    MaskedDQN = mods["masked_dqn"].MaskedDQN
    OBS_VERSION_V103F = mods["obs_v103f"].OBS_VERSION_V103F
    OBS_SCHEMA_HASH = mods["obs_v103f"].OBS_SCHEMA_HASH
    make_policies_v103f = mods["policies_v103f"].make_policies_v103f
    make_b3_policies_v103f = mods["policies_v103f"].make_b3_policies_v103f
    _canonical_json_sha256 = mods["scenario_runner_v103f"]._canonical_json_sha256
    policy_path_audit = mods["scenario_runner_v103f"].policy_path_audit
    run_policy_v103f = mods["scenario_runner_v103f"].run_policy_v103f
    DummyVecEnv = importlib.import_module("stable_baselines3.common.vec_env").DummyVecEnv
    _task = test_mod._task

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

    audit_identity = {
        "script_version": "WP5A_independent_audit_v3",
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "target_sim_dir": str(sim_dir),
        "commit_requested": commit,
        "commit_source": commit_source,
        "commit_binding": binding,
        "commit_binding_verified": binding["verified"],
        "effective_commit_label": commit if binding["verified"] else "UNVERIFIED:" + str(commit),
        "module_evidence": module_evidence,
    }
    result = {
        "audit_identity": audit_identity,
        "commit": audit_identity["effective_commit_label"],
        "policy_path_audit_summary": summary,
        "independent_replay_check": independent,
        "physical_divergence_negative_probes": divergence_probes,
        "prefix_physical_divergence_probe": prefix_divergence_probe,
    }
    (out_dir / "independent_audit_v3_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "Day4 true-path audit v3 (commit-bound, dynamic-import, full module evidence)",
        f"effective_commit={audit_identity['effective_commit_label']} binding_verified={binding['verified']}",
        f"target_sim_dir={sim_dir}",
        f"commit_binding={json.dumps({k: binding[k] for k in ('verified','files_compared','expected_files','reason') if k in binding}, ensure_ascii=False)}",
        f"required_modules={module_evidence['required_module_count']} all_sim_modules={module_evidence['all_sim_module_count']}",
    ]
    for name in NAMES:
        s = summary[name]
        lines.append(f"{name}: first_mask_diff_index={s['first_mask_diff_index']} "
                     f"purity={s['policy_purity_ok']} prefix={s['prefix_equal']} "
                     f"post_action={s['post_action_hash_ok']} independent_ok={independent[name]['ok']}")
    lines.append("divergence_probes=" + json.dumps(
        {k: v["detected"] for k, v in divergence_probes.items()}, ensure_ascii=False))
    lines.append("prefix_divergence_detected=" + str(prefix_divergence_probe["detected"]))
    (out_dir / "independent_audit_v3.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
