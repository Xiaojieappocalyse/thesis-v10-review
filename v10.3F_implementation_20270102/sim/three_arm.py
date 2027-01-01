# -*- coding: utf-8 -*-
"""A1.2 三臂试点 v2：arm2 支持**多训练种子**（跨种子均值±sd）。

臂：arm0 完美贪心（上界参考）/ arm1 受限贪心（LoadView）/ arm2 受限 PPO（多模型均值）。
统计：逐种子配对 bootstrap 95%CI + 符号检验 + 配对 Wilcoxon（预注册复核）。
用法：python three_arm.py --models models/ppo_v8r_42.zip,models/ppo_v8r_43.zip --seeds 30
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time

import numpy as np
from scipy.stats import wilcoxon
from sb3_contrib import MaskablePPO

import config as C
from generator import generate
from env import Simulator
from policies import make_policies
from metrics import summarize
from load_view import LoadView
from eval_ppo import make_ppo_policy

LOADS = [2.5, 3.0, 3.5]
SENS_DELAYS = [20.0, 60.0]


def run_arm(tasks, policy, delay=None, noise=0.0, seed=0):
    sim = Simulator()
    view = LoadView(delay, noise, seed) if delay is not None else None
    recs, _ = sim.run(tasks, policy, load_view=view)
    return summarize(recs)


def stable_seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:7], 16)


def boot_ci(values, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    means = np.array([rng.choice(v, size=len(v), replace=True).mean() for _ in range(n_boot)])
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sign_test(diffs):
    nz = np.asarray(diffs, dtype=float)
    nz = nz[np.abs(nz) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    k = max(int((nz > 0).sum()), n - int((nz > 0).sum()))
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models/ppo_v8r_42.zip")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--delay", type=float, default=5.0)
    ap.add_argument("--noise", type=float, default=0.3)
    args = ap.parse_args()

    paths = [p.strip() for p in args.models.split(",") if p.strip()]
    ppos = [make_ppo_policy(MaskablePPO.load(p)) for p in paths]
    K = len(ppos)

    run_id = time.strftime("%Y%m%d_%H%M") + "_three_arm_multi"
    out_dir = os.path.join("..", "results", run_id)
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    t0 = time.time()
    for load in LOADS:
        for seed in range(1, args.seeds + 1):
            tasks = generate(seed, load_mult=load, burst_mult=3.0)
            pols = make_policies(seed)
            m0 = run_arm(tasks, pols["greedy_ept"])
            m1 = run_arm(tasks, pols["greedy_ept"], args.delay, args.noise, seed + 500)
            m2s = [run_arm(tasks, ppos[i], args.delay, args.noise, seed + 1000) for i in range(K)]
            sens = {d: run_arm(tasks, pols["greedy_ept"], d, args.noise, seed + 900 + int(d)) for d in SENS_DELAYS}
            row = {"load": load, "seed": seed,
                   "arm0_L1": m0["viol_L1"], "arm0_L2": m0["viol_L2"], "arm0_energy": m0["energy"],
                   "arm1_L1": m1["viol_L1"], "arm1_L2": m1["viol_L2"], "arm1_energy": m1["energy"],
                   "arm2_L1": float(np.mean([m["viol_L1"] for m in m2s])),
                   "arm2_L1_sd": float(np.std([m["viol_L1"] for m in m2s])),
                   "arm2_L2": float(np.mean([m["viol_L2"] for m in m2s])),
                   "arm2_energy": float(np.mean([m["energy"] for m in m2s])),
                   **{f"arm2_L1_m{i}": m2s[i]["viol_L1"] for i in range(K)},
                   **{f"arm1_d{int(d)}_L1": sens[d]["viol_L1"] for d in SENS_DELAYS}}
            rows.append(row)
        print(f"load={load} done ({time.time()-t0:.0f}s)", flush=True)

    csv_path = os.path.join(out_dir, "three_arm_multi.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    print("\n== 汇总（30 种子，mean [95%CI]） ==")
    for load in LOADS:
        sub = [r for r in rows if r["load"] == load]
        for arm in ("arm0", "arm1", "arm2"):
            mu, lo, hi = boot_ci([r[f"{arm}_L1"] for r in sub], seed=stable_seed(load, arm))
            e_mu = float(np.mean([r[f"{arm}_energy"] for r in sub]))
            l2 = float(np.mean([r[f"{arm}_L2"] for r in sub]))
            print(f"load={load} {arm}: L1={mu:.4f} [{lo:.4f},{hi:.4f}]  L2={l2:.4f}  能耗={e_mu:.1f}J")
        for i in range(K):
            mu = float(np.mean([r[f"arm2_L1_m{i}"] for r in sub]))
            print(f"   arm2 训练种子模型{i}: L1={mu:.4f}")
        sd = float(np.mean([r["arm2_L1_sd"] for r in sub]))
        print(f"   arm2 跨训练种子 sd（逐评估种子内）均值 = {sd:.4f}")
        diffs = [r["arm1_L1"] - r["arm2_L1"] for r in sub]
        dmu, dlo, dhi = boot_ci(diffs, seed=stable_seed(load))
        p_sign = sign_test(diffs)
        try:
            _, p_w = wilcoxon(np.array([r["arm1_L1"] for r in sub]), np.array([r["arm2_L1"] for r in sub]), zero_method="wilcox")
        except ValueError:
            p_w = float("nan")
        rel = dmu / float(np.mean([r["arm1_L1"] for r in sub])) * 100
        print(f"   arm1-arm2 = {dmu:+.4f} [{dlo:+.4f},{dhi:+.4f}]  符号检验 p={p_sign:.2e}  Wilcoxon p={p_w:.2e}  相对降低 {rel:.1f}%")
        for d in SENS_DELAYS:
            mu = float(np.mean([r[f"arm1_d{int(d)}_L1"] for r in sub]))
            print(f"   敏感性 arm1 delay={d:.0f}s: L1={mu:.4f}")
    metadata = {
        "script": "three_arm.py", "args": vars(args),
        "loads": LOADS, "burst": 3.0, "seeds": list(range(1, args.seeds + 1)),
        "models": [os.path.abspath(p) for p in paths],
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
