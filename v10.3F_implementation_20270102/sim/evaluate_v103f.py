# -*- coding: utf-8 -*-
"""v10.3-F 26D 评估入口（D3-0）与 DQN checkpoint 版本门。

- 只使用 26D schema / final_mask；旧 evaluate_all.py 保留 18b 历史用途；
- DQN loader 在真正 DQN.load 之前校验 metadata 的 obs_version + obs_schema_hash，
  并在加载后校验 observation_space 为 26；
- 本模块返回 rows/events，不直接写磁盘，避免调用方传任意输出路径。
"""
import argparse
import json
import os

from obs_v103f import (OBS_VERSION_V103F, OBS_DIM_V103F, OBS_SCHEMA_HASH,
                       validate_obs_meta)
from load_state_model import RunStateModel
from generator import generate
from policies_v103f import make_policies_v103f
from scenario_runner_v103f import run_policy_v103f
from metrics import summarize

STATE_SCENARIOS = ("E3", "E4", "E4-neutral")


def load_dqn_v103f(model_path, metadata_path, device="cpu"):
    """真实 DQN loader：metadata 不匹配/18b/缺 schema hash 直接拒绝。"""
    from stable_baselines3 import DQN
    if not os.path.isfile(metadata_path):
        raise RuntimeError(f"缺少 DQN metadata: {metadata_path}")
    with open(metadata_path, encoding="utf-8") as f:
        meta = json.load(f)
    obs_meta = meta.get("obs_meta")
    if obs_meta is None:
        obs_meta = {"obs_version": meta.get("obs_version"),
                    "obs_schema_hash": meta.get("obs_schema_hash")}
    validate_obs_meta(obs_meta, expected_schema_hash=OBS_SCHEMA_HASH)
    model = DQN.load(model_path, device=device)
    shape = tuple(getattr(model.observation_space, "shape", ()))
    if shape != (OBS_DIM_V103F,):
        raise RuntimeError(f"DQN observation_space={shape} != ({OBS_DIM_V103F},)")
    return model


def evaluate_v103f(scenario="E4", seeds=(1,), load_mult=1.0, burst_mult=1.0,
                   policies=("static_rule", "edf", "greedy_ept"),
                   state_seed_offset=7001):
    """最小 26D 批量评估：同 seed 共享 task trace/state；返回 (rows, events)。"""
    rows, event_rows = [], []
    for seed in seeds:
        state_model = (RunStateModel(seed=int(seed) * 1000 + state_seed_offset)
                       if scenario in STATE_SCENARIOS else None)
        tasks = generate(int(seed) * 1000, load_mult=load_mult, burst_mult=burst_mult,
                         scenario=scenario, state_model=state_model)
        pols = make_policies_v103f(seed=int(seed), scenario=scenario, state_model=state_model)
        for name in policies:
            choose = pols[name]
            recs, util, events = run_policy_v103f(
                tasks, choose, scenario=scenario, state_model=state_model,
                policy_name=name)
            m = summarize(recs)
            m.update(util)
            m.update({"scenario": scenario, "seed": int(seed), "policy": name,
                      "n_tasks": len(tasks), "n_served": len(recs),
                      "obs_version": OBS_VERSION_V103F,
                      "obs_schema_hash": OBS_SCHEMA_HASH})
            rows.append(m)
            event_rows.extend(events)
    return rows, event_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="E4")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--load", type=float, default=1.0)
    ap.add_argument("--burst", type=float, default=1.0)
    args = ap.parse_args()
    seeds = []
    for part in args.seeds.split(","):
        if "-" in part:
            a, b = part.split("-"); seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    rows, events = evaluate_v103f(args.scenario, seeds, args.load, args.burst)
    print(f"evaluated rows={len(rows)} events={len(events)} schema={OBS_SCHEMA_HASH}")


if __name__ == "__main__":
    main()
