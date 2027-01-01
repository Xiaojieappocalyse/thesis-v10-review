# -*- coding: utf-8 -*-
"""v5 vs v5b 单因子配对复核（obs tf 信息贡献），30 种子。

v5 = 19 维 obs（含 tf1/tf2）；v5b = 19 维但 tf 维置常数（mask_tf）。
其余训练设置相同（200k、load 2.5/burst 3）。完美观测评估。
输出：results/<run_id>/v5_v5b.csv + 控制台 markdown 表。
"""
import csv
import os
import time

import numpy as np
from scipy.stats import wilcoxon
from sb3_contrib import MaskablePPO

from generator import generate
from env import Simulator
from policies import make_policies, QUEUE_ORDER
from metrics import summarize
from eval_ppo import make_ppo_policy

LOADS = [2.0, 3.0]
BURST = 3.0
SEEDS = list(range(1, 31))


def boot_ci(values, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    means = np.array([rng.choice(v, size=len(v), replace=True).mean() for _ in range(n_boot)])
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run(tasks, choose):
    recs, _ = Simulator(queue_order="fifo").run(tasks, choose)
    return summarize(recs)


def main():
    pols = {
        "v5": make_ppo_policy(MaskablePPO.load(os.path.join("models", "ppo_v5.zip"))),
        "v5b": make_ppo_policy(MaskablePPO.load(os.path.join("models", "ppo_v5b.zip"))),
    }
    out_dir = os.path.join("..", "results", time.strftime("%Y%m%d_%H%M") + "_v5_v5b_paired")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for load in LOADS:
        for seed in SEEDS:
            tasks = generate(seed, load_mult=load, burst_mult=BURST)
            base = make_policies(seed)["greedy_ept"]
            m = {k: run(tasks, f) for k, f in [("greedy", base)] + list(pols.items())}
            rows.append({"load": load, "seed": seed,
                         **{f"{k}_L1": m[k]["viol_L1"] for k in m},
                         **{f"{k}_L2": m[k]["viol_L2"] for k in m},
                         **{f"{k}_energy": m[k]["energy"] for k in m}})
        print(f"load={load} done", flush=True)

    path = os.path.join(out_dir, "v5_v5b.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n| load | 策略 | L1 违约 | L2 违约 | 能耗 |")
    print("|---|---|---|---|---|")
    for load in LOADS:
        sub = [r for r in rows if r["load"] == load]
        for k in ("greedy", "v5", "v5b"):
            print(f"| {load:g}× | {k} | {np.mean([r[k+'_L1'] for r in sub])*100:.2f}% | "
                  f"{np.mean([r[k+'_L2'] for r in sub])*100:.2f}% | {np.mean([r[k+'_energy'] for r in sub]):.1f}J |")
        d = [r["v5b_L1"] - r["v5_L1"] for r in sub]  # >0 表示 v5 更低
        mu, lo, hi = boot_ci(d, seed=int(load * 10))
        nz = [x for x in d if abs(x) > 1e-12]
        try:
            _, p = wilcoxon([r["v5b_L1"] for r in sub], [r["v5_L1"] for r in sub], zero_method="wilcox")
        except ValueError:
            p = float("nan")
        print(f"\nload={load:g}: v5b−v5 = {mu*100:+.3f}pp [{lo*100:+.3f},{hi*100:+.3f}]，Wilcoxon p={p:.3g}，"
              f"非零对 {len(nz)}/{len(d)}，v5 胜 {sum(1 for x in d if x > 1e-12)} 对\n")
    print("->", path)


if __name__ == "__main__":
    main()
