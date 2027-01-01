# -*- coding: utf-8 -*-
"""零样本 PPO 评估（2026-12-05，v10 完美观测模型 → 受限观测）。

对 v10 主模型在 5s/±30% 受限观测下做 3 负载 × 30 种子评估，
与 arm1（受限贪心）、arm2（受限重训 PPO）对照。
用法：python zero_shot_eval.py --model models/ppo_v10.zip --seeds 30
"""
import argparse
import csv
import json
import os
import platform
import sys
import time

import numpy as np
from sb3_contrib import MaskablePPO

from generator import generate
import config as C
from env import Simulator
from metrics import summarize
from load_view import LoadView
from eval_ppo import make_ppo_policy

LOADS = [2.5, 3.0, 3.5]


def run_arm(tasks, policy, delay=None, noise=0.0, seed=0):
    sim = Simulator()
    view = LoadView(delay, noise, seed) if delay is not None else None
    recs, _ = sim.run(tasks, policy, load_view=view)
    return summarize(recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", type=int, default=30)
    args = ap.parse_args()
    pol = make_ppo_policy(MaskablePPO.load(args.model))

    run_id = time.strftime("%Y%m%d_%H%M") + "_zero_shot_v11D"
    out_dir = os.path.join("..", "results", run_id)
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for load in LOADS:
        for seed in range(1, args.seeds + 1):
            tasks = generate(seed, load_mult=load, burst_mult=3.0)
            m = run_arm(tasks, pol, 5.0, 0.3, seed + 1000)
            rows.append({"load": load, "seed": seed,
                         "L1": m["viol_L1"], "L2": m["viol_L2"], "energy": m["energy"]})
        print(f"load={load} done", flush=True)

    csv_path = os.path.join(out_dir, "zero_shot.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    print("\n== 零样本 PPO（5s/±30%） ==")
    summary = {}
    for load in LOADS:
        sub = [r for r in rows if r["load"] == load]
        s = {k: float(np.mean([r[k] for r in sub])) for k in ("L1", "L2", "energy")}
        s["L1_sd"] = float(np.std([r["L1"] for r in sub]))
        summary[load] = s
        print(f"load={load}: L1={s['L1']:.4f} (sd {s['L1_sd']:.4f}) L2={s['L2']:.4f} energy={s['energy']:.1f}J")
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    metadata = {
        "script": "zero_shot_eval.py", "args": vars(args),
        "loads": LOADS, "burst": 3.0, "seeds": list(range(1, args.seeds + 1)),
        "model": os.path.abspath(args.model),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": " ".join(sys.argv),
        "core_sha256": C.core_sha256(), "code_sha256": C.code_sha256(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
        **C.formal_meta(),
    }
    json.dump(metadata, open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\nCSV -> {csv_path}")


if __name__ == "__main__":
    main()
