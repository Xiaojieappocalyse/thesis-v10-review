# -*- coding: utf-8 -*-
"""等级敏感性实验（→ 开题/第 5 章）：deadline × {0.7,1.0,1.3,1.5} 扫描。

目的：验证"PPO≈/优于静态规则"与"受限观测下 arm2<arm1"的结论是否依赖
时延等级的具体数值（等级为研究假设时的防线）。
场景：load 3.0 × burst 3；20 种子；主策略 3 基线 + PPO(v7) + 三臂(arm0/1/2)。
用法：python sensitivity_deadline.py [--seeds 20]
"""
import argparse
import csv
import os
import time

import numpy as np
from sb3_contrib import MaskablePPO

import config as C
from generator import generate, _min_latency
from env import Simulator
from policies import make_policies
from metrics import summarize
from load_view import LoadView
from eval_ppo import make_ppo_policy

FACTORS = [0.7, 1.0, 1.3, 1.5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/ppo_v7.zip")
    ap.add_argument("--model-r", default="models/ppo_v7r.zip")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--load", type=float, default=3.0)
    args = ap.parse_args()

    ppo = make_ppo_policy(MaskablePPO.load(args.model))
    ppo_r = make_ppo_policy(MaskablePPO.load(args.model_r))
    run_id = time.strftime("%Y%m%d_%H%M") + "_sensitivity"
    out_dir = os.path.join("..", "results", run_id)
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for factor in FACTORS:
        for seed in range(1, args.seeds + 1):
            tasks = generate(seed, load_mult=args.load, burst_mult=3.0,
                             deadline_scale=factor)
            pols = make_policies(seed)

            def run(policy, delay=None, view_seed=0):
                sim = Simulator()
                view = LoadView(delay, 0.3, view_seed) if delay else None
                recs, _ = sim.run(tasks, policy, load_view=view)
                return summarize(recs)

            m_static = run(pols["static_rule"])
            m_greedy = run(pols["greedy_ept"])
            m_edge = run(pols["all_edge"])
            m_ppo = run(ppo)
            arm0 = run(pols["greedy_ept"])
            arm1 = run(pols["greedy_ept"], 5.0, seed + 500)
            arm2 = run(ppo_r, 5.0, seed + 1000)
            rows.append({"factor": factor, "seed": seed,
                         "static": m_static["viol_L1"], "greedy": m_greedy["viol_L1"],
                         "alledge": m_edge["viol_L1"], "ppo": m_ppo["viol_L1"],
                         "arm0": arm0["viol_L1"], "arm1": arm1["viol_L1"], "arm2": arm2["viol_L1"]})

    print(f"{'factor':>6} {'static':>7} {'greedy':>7} {'alledge':>7} {'ppo':>7} "
          f"{'arm0':>7} {'arm1':>7} {'arm2':>7}")
    for factor in FACTORS:
        sub = [r for r in rows if r["factor"] == factor]

        def mean(k):
            return float(np.mean([r[k] for r in sub]))

        print(f"{factor:>6.1f} {mean('static'):>7.3f} {mean('greedy'):>7.3f} {mean('alledge'):>7.3f} "
              f"{mean('ppo'):>7.3f} {mean('arm0'):>7.3f} {mean('arm1'):>7.3f} {mean('arm2'):>7.3f}")

    print("\n稳健性判据（逐种子符号一致率）：")
    for factor in FACTORS:
        sub = [r for r in rows if r["factor"] == factor]
        ppo_lt_static = sum(1 for r in sub if r["ppo"] < r["static"]) / len(sub)
        arm2_lt_arm1 = sum(1 for r in sub if r["arm2"] < r["arm1"]) / len(sub)
        print(f"factor={factor}: PPO<static {ppo_lt_static:.0%}; arm2<arm1 {arm2_lt_arm1:.0%}")

    csv_path = os.path.join(out_dir, "sensitivity_deadline.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nCSV -> {csv_path}")


if __name__ == "__main__":
    main()
