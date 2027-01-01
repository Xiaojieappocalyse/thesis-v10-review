# -*- coding: utf-8 -*-
"""PPO 包络敏感性（评估级）：delay {5,20,60}s × ±30%，5 个受限模型 × 30 种子。

目的：补检查点评审“PPO 只扫了 5s 单包络”的缺口，回答“结论是否依赖包络”。
口径：PPO 不重训（仅在 5s/±30% 下训练），其余包络为纯评估级外推；描述性报告。
"""
import argparse
import csv
import os
import time

import numpy as np
from sb3_contrib import MaskablePPO

from generator import generate
from env import Simulator
from policies import make_policies
from metrics import summarize
from load_view import LoadView
from eval_ppo import make_ppo_policy

LOADS = [2.5, 3.0, 3.5]
DELAYS = [5.0, 20.0, 60.0]
NOISE = 0.3
SEEDS = list(range(1, 31))
MODELS = [f"models/ppo_v8r_{s}.zip" for s in (42, 43, 44, 45, 46)]


def run(tasks, policy, delay, seed):
    recs, _ = Simulator().run(tasks, policy, load_view=LoadView(delay, NOISE, seed))
    return summarize(recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    args = ap.parse_args()
    model_paths = [x.strip() for x in args.models.split(",") if x.strip()]
    seeds = SEEDS[:args.seeds]
    ppos = [make_ppo_policy(MaskablePPO.load(p)) for p in model_paths]
    out_dir = os.path.join("..", "results", time.strftime("%Y%m%d_%H%M") + "_ppo_envelope")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    t0 = time.time()
    for load in LOADS:
        for seed in seeds:
            tasks = generate(seed, load_mult=load, burst_mult=3.0)
            greedy = make_policies(seed)["greedy_ept"]
            for d in DELAYS:
                m1 = run(tasks, greedy, d, seed + 500)
                m2s = [run(tasks, p, d, seed + 1000) for p in ppos]
                rows.append({"load": load, "seed": seed, "delay": d,
                             "arm1_L1": m1["viol_L1"], "arm1_energy": m1["energy"],
                             "arm2_L1": float(np.mean([m["viol_L1"] for m in m2s])),
                             "arm2_L1_sd": float(np.std([m["viol_L1"] for m in m2s])),
                             "arm2_energy": float(np.mean([m["energy"] for m in m2s]))})
        print(f"load={load} done ({time.time()-t0:.0f}s)", flush=True)

    path = os.path.join(out_dir, "ppo_envelope.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    print("\n| load | delay | arm1 受限贪心 | arm2 受限 PPO | 差(pp) |")
    print("|---|---|---|---|---|")
    for load in LOADS:
        for d in DELAYS:
            sub = [r for r in rows if r["load"] == load and r["delay"] == d]
            a1 = np.mean([r["arm1_L1"] for r in sub]) * 100
            a2 = np.mean([r["arm2_L1"] for r in sub]) * 100
            print(f"| {load:g}× | {d:.0f}s | {a1:.2f}% | {a2:.2f}% | {a1-a2:+.2f} |")
    print("->", path)


if __name__ == "__main__":
    main()
