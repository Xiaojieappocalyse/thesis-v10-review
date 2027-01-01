# -*- coding: utf-8 -*-
"""DQN vs PPO vs 规则基线（3 负载 × 30 种子，2026-12-05）。

用途：回答“为什么 PPO 而不是 DQN”——算法选择消融，不靠引用。
- DQN 评估时对 Q 值做动作掩码（非法本地动作置 -inf）；
- PPO 用 v10 主模型；
- 基线：greedy_ept / static_rule。
用法：python dqn_compare.py --dqn models/dqn_v10.zip --ppo models/ppo_v10.zip --seeds 30
"""
import argparse
import csv
import json
import os
import platform
import sys
import time

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3 import DQN

import config as C
from eval_ppo import build_obs, make_ppo_policy
from evaluate_all import run_policy

LOADS = [2.5, 3.0, 3.5]


def make_dqn_policy(model):
    def choose(task, edges, cloud):
        obs = build_obs(task, edges, cloud)
        with torch.no_grad():
            q = model.q_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).cpu().numpy()[0]
        mask = np.array([bool(task.local_rule_ok), True, True, True])
        q = np.where(mask, q, -np.inf)
        return ("local", "edge1", "edge2", "cloud")[int(np.argmax(q))]
    return choose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dqn", required=True)
    ap.add_argument("--ppo", required=True)
    ap.add_argument("--seeds", type=int, default=30)
    args = ap.parse_args()

    dqn = DQN.load(args.dqn)
    dqn_choose = make_dqn_policy(dqn)
    ppo = MaskablePPO.load(args.ppo)
    ppo_choose = make_ppo_policy(ppo)

    run_id = time.strftime("%Y%m%d_%H%M") + "_dqn_compare_v11D"
    out_dir = os.path.join("..", "results", run_id)
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    t0 = time.time()
    for load in LOADS:
        for seed in range(1, args.seeds + 1):
            row = {"load": load, "seed": seed}
            for name, choose in [("dqn", dqn_choose), ("ppo", ppo_choose),
                                 ("greedy_ept", None), ("static_rule", None)]:
                if choose is None:
                    from policies import make_policies
                    choose = make_policies(seed)[name]
                m = run_policy(name, choose, load, 3.0, seed)
                row[f"{name}_L1"] = m["viol_L1"]
                row[f"{name}_L2"] = m["viol_L2"]
                row[f"{name}_energy"] = m["energy"]
            rows.append(row)
        print(f"load={load} done ({time.time()-t0:.0f}s)", flush=True)

    csv_path = os.path.join(out_dir, "dqn_compare.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    print("\n== 汇总（均值） ==")
    summary = {}
    for load in LOADS:
        sub = [r for r in rows if r["load"] == load]
        s = {k: float(np.mean([r[k] for r in sub])) for k in sub[0] if k not in ("load", "seed")}
        summary[load] = s
        print(f"load={load}: L1 dqn={s['dqn_L1']:.4f} ppo={s['ppo_L1']:.4f} "
              f"greedy={s['greedy_ept_L1']:.4f} static={s['static_rule_L1']:.4f}")
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nCSV -> {csv_path}")


if __name__ == "__main__":
    main()
