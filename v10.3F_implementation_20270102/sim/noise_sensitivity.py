# -*- coding: utf-8 -*-
"""噪声幅度敏感性（2026-12-05）：arm1 受限贪心 vs arm2 受限重训 PPO。

补充 ±10% 与 ±50% 两档（±30% 已有三臂结果），delay=5s，3 负载 × 30 种子。
用法：python noise_sensitivity.py --models models/ppo_v10r_42.zip,... --seeds 30
"""
import argparse
import csv
import json
import os
import time

import numpy as np
from sb3_contrib import MaskablePPO

from generator import generate
from env import Simulator
from metrics import summarize
from load_view import LoadView
from eval_ppo import make_ppo_policy
from policies import make_policies

LOADS = [2.5, 3.0, 3.5]
NOISES = [0.1, 0.5]
DELAY = 5.0


def run_arm(tasks, policy, delay=None, noise=0.0, seed=0):
    sim = Simulator()
    view = LoadView(delay, noise, seed) if delay is not None else None
    recs, _ = sim.run(tasks, policy, load_view=view)
    return summarize(recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models/ppo_v10r_42.zip,models/ppo_v10r_43.zip,models/ppo_v10r_44.zip,models/ppo_v10r_45.zip,models/ppo_v10r_46.zip")
    ap.add_argument("--seeds", type=int, default=30)
    args = ap.parse_args()

    paths = [p.strip() for p in args.models.split(",") if p.strip()]
    ppos = [make_ppo_policy(MaskablePPO.load(p)) for p in paths]
    K = len(ppos)

    run_id = time.strftime("%Y%m%d_%H%M") + "_noise_sens"
    out_dir = os.path.join("..", "results", run_id)
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    t0 = time.time()
    for noise in NOISES:
        for load in LOADS:
            for seed in range(1, args.seeds + 1):
                tasks = generate(seed, load_mult=load, burst_mult=3.0)
                pols = make_policies(seed)
                m1 = run_arm(tasks, pols["greedy_ept"], DELAY, noise, seed + 500)
                m2s = [run_arm(tasks, ppos[i], DELAY, noise, seed + 1000) for i in range(K)]
                rows.append({
                    "noise": noise, "load": load, "seed": seed,
                    "arm1_L1": m1["viol_L1"], "arm1_L2": m1["viol_L2"], "arm1_energy": m1["energy"],
                    "arm2_L1": float(np.mean([m["viol_L1"] for m in m2s])),
                    "arm2_L2": float(np.mean([m["viol_L2"] for m in m2s])),
                    "arm2_energy": float(np.mean([m["energy"] for m in m2s])),
                })
            print(f"noise={noise} load={load} done ({time.time()-t0:.0f}s)", flush=True)

    csv_path = os.path.join(out_dir, "noise_sensitivity.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    print("\n== 汇总（均值） ==")
    summary = {}
    for noise in NOISES:
        for load in LOADS:
            sub = [r for r in rows if r["noise"] == noise and r["load"] == load]
            s = {k: float(np.mean([r[k] for r in sub])) for k in sub[0] if k not in ("noise", "load", "seed")}
            summary[f"{noise}_{load}"] = s
            print(f"noise=±{noise:.0%} load={load}: arm1={s['arm1_L1']:.4f} arm2={s['arm2_L1']:.4f} "
                  f"(arm1−arm2={s['arm1_L1']-s['arm2_L1']:+.4f})")
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nCSV -> {csv_path}")


if __name__ == "__main__":
    main()
