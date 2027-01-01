# -*- coding: utf-8 -*-
"""held-out 分布外扰动（2026-12-05，可选）：deadline 紧/松 + 任务混合扰动。

用 v10 主模型，在 3 个扰动场景 × 30 held-out 种子（31–60）上比较 PPO / 贪心 / 静态规则。
注意：这是描述性稳健性检查，不是分布外泛化的强证据。
用法：python heldout_perturb.py --model models/ppo_v10.zip --seeds 31-60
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
from eval_ppo import make_ppo_policy
from policies import make_policies

SCENARIOS = [
    {"name": "tight_deadline", "deadline_scale": 0.9, "mix_scale": None},
    {"name": "loose_deadline", "deadline_scale": 1.1, "mix_scale": None},
    {"name": "mix_shift", "deadline_scale": 1.0, "mix_scale": {"alarm": 1.2, "qa": 0.8}},
]


def parse_seeds(s):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", default="31-60")
    ap.add_argument("--load", type=float, default=3.0)
    ap.add_argument("--burst", type=float, default=2.0)
    args = ap.parse_args()

    ppo = make_ppo_policy(MaskablePPO.load(args.model))
    seeds = parse_seeds(args.seeds)
    run_id = time.strftime("%Y%m%d_%H%M") + "_heldout_perturb_v11D"
    out_dir = os.path.join("..", "results", run_id)
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for sc in SCENARIOS:
        for seed in seeds:
            tasks = generate(seed, load_mult=args.load, burst_mult=args.burst,
                             deadline_scale=sc["deadline_scale"], mix_scale=sc["mix_scale"])
            pols = make_policies(seed)
            for name, choose in [("ppo", ppo), ("greedy_ept", pols["greedy_ept"]),
                                 ("static_rule", pols["static_rule"])]:
                sim = Simulator()
                recs, _ = sim.run(tasks, choose)
                m = summarize(recs)
                rows.append({"scenario": sc["name"], "seed": seed, "policy": name,
                             "L1": m["viol_L1"], "L2": m["viol_L2"], "energy": m["energy"]})
        print(f"{sc['name']} done", flush=True)

    csv_path = os.path.join(out_dir, "heldout_perturb.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    print("\n== 汇总（均值） ==")
    for sc in SCENARIOS:
        for pol in ("ppo", "greedy_ept", "static_rule"):
            sub = [r for r in rows if r["scenario"] == sc["name"] and r["policy"] == pol]
            print(f"{sc['name']:15s} {pol:12s} L1={np.mean([r['L1'] for r in sub]):.4f} "
                  f"L2={np.mean([r['L2'] for r in sub]):.4f}")
    print(f"\nCSV -> {csv_path}")


if __name__ == "__main__":
    main()
