# -*- coding: utf-8 -*-
"""A2/A3 统一评估（统计预注册版，→ 第 5 章）。

预注册要点（跑数前固定，见《统计预注册》）：
- 场景：load × burst 网格（默认 7×2=14 格，含 4×/5× 过载区）；
- 策略：8 基线 + PPO = 9；
- 种子：评估种子区间（默认 1–30），全策略共享同 trace（共同随机数配对）；训练种子 42–46 ∉ 评估区间；
- trace 段数：**格级固定规则**（load≤1:3 段，≤2:2 段，否则 1 段），与策略无关；
- 统计单元=种子：均值、种子级 bootstrap 95%CI（5000 次）、中位数/IQR；
- 检验族（预注册）：PPO vs {greedy_ept, static_rule, edf} 的 L1 违约率，配对 Wilcoxon（双侧）+ Holm 校正；
- 零事件格：报 Clopper-Pearson 95% 上界（rule of three），不做检验；
- 指标：L1/L2 违约、各类型 P95、L1/L2 平均时延、加权超期、能耗、各池利用率。

用法：
  python evaluate_all.py --model models/ppo_v8.zip --loads 1,1.5,2,2.5,3,4,5 --bursts 1,3 --seeds 1-30 --tag dev
  python evaluate_all.py --model models/ppo_v8.zip --loads 2.7,3.5 --bursts 2 --seeds 31-60 --tag heldout
"""
import argparse
import csv
import hashlib
import json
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
from policies import make_policies, QUEUE_ORDER
from metrics import summarize
from eval_ppo import make_ppo_policy

BASELINES = ["static_rule", "all_edge", "all_cloud", "nearest_feasible",
             "greedy_ept", "greedy_energy", "edf", "random"]
TEST_FAMILY = [("ppo", "greedy_ept"), ("ppo", "static_rule"), ("ppo", "edf")]


def segments_for(load: float) -> int:
    """格级固定 trace 段数（与策略无关）。"""
    return 3 if load <= 1.0 else (2 if load <= 2.0 else 1)


def parse_seeds(s: str):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def stable_seed(*parts) -> int:
    """跨进程稳定的 bootstrap 种子（不用 hash()，避免 PYTHONHASHSEED 影响）。"""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:7], 16)


def run_policy(policy_name, choose, load, burst, seed):
    recs_all, utils = [], []
    for s in range(segments_for(load)):
        tasks = generate(seed * 100 + s, load_mult=load, burst_mult=burst)
        sim = Simulator(queue_order=QUEUE_ORDER.get(policy_name, "fifo"))
        recs, util = sim.run(tasks, choose)
        recs_all.extend(recs)
        utils.append(util)
    m = summarize(recs_all)
    for k in utils[0]:
        m[k] = float(np.mean([u[k] for u in utils]))
    m["n_tasks"] = len(recs_all)
    return m


def boot_ci(values, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    means = np.array([rng.choice(v, size=len(v), replace=True).mean() for _ in range(n_boot)])
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--loads", default="1,1.5,2,2.5,3,4,5")
    ap.add_argument("--bursts", default="1,3")
    ap.add_argument("--seeds", default="1-30")
    ap.add_argument("--tag", default="dev")
    args = ap.parse_args()

    loads = [float(x) for x in args.loads.split(",")]
    bursts = [float(x) for x in args.bursts.split(",")]
    seeds = parse_seeds(args.seeds)
    ppo = make_ppo_policy(MaskablePPO.load(args.model))

    run_id = time.strftime("%Y%m%d_%H%M") + f"_evalall_{args.tag}"
    out_dir = os.path.join("..", "results", run_id)
    os.makedirs(out_dir, exist_ok=True)

    per_seed = []
    t0 = time.time()
    for load in loads:
        for burst in bursts:
            for seed in seeds:
                pols = make_policies(seed)
                for name in BASELINES:
                    m = run_policy(name, pols[name], load, burst, seed)
                    per_seed.append({"load": load, "burst": burst, "policy": name, "seed": seed, **m})
                m = run_policy("ppo", ppo, load, burst, seed)
                per_seed.append({"load": load, "burst": burst, "policy": "ppo", "seed": seed, **m})
            print(f"grid load={load} burst={burst} done ({time.time()-t0:.0f}s)", flush=True)

    keys = ["viol_L1", "viol_L2", "lat_L1", "lat_L2", "tard", "energy",
            "p95_alarm", "p95_inspection", "p95_qa",
            "edge1_util", "edge2_util", "cloud_util", "n_tasks"]
    agg_rows = []
    for load in loads:
        for burst in bursts:
            for pol in BASELINES + ["ppo"]:
                sub = [r for r in per_seed if r["load"] == load and r["burst"] == burst and r["policy"] == pol]
                row = {"load": load, "burst": burst, "policy": pol, "n_seeds": len(sub)}
                for k in keys:
                    vals = [r[k] for r in sub]
                    if k == "n_tasks":
                        row[k] = float(np.mean(vals)); continue
                    mu, lo, hi = boot_ci(vals, seed=stable_seed(load, burst, pol, k))
                    row[f"{k}_mean"], row[f"{k}_lo"], row[f"{k}_hi"] = mu, lo, hi
                    row[f"{k}_median"] = float(np.median(vals))
                agg_rows.append(row)

    # 检验族 + 零事件处理
    tests = []
    for load in loads:
        for burst in bursts:
            for a, b in TEST_FAMILY:
                ra = {r["seed"]: r for r in per_seed if r["load"] == load and r["burst"] == burst and r["policy"] == a}
                rb = {r["seed"]: r for r in per_seed if r["load"] == load and r["burst"] == burst and r["policy"] == b}
                common = sorted(set(ra) & set(rb))
                va = np.array([ra[s]["viol_L1"] for s in common])
                vb = np.array([rb[s]["viol_L1"] for s in common])
                n_a = np.array([ra[s]["n_tasks"] for s in common])
                n_b = np.array([rb[s]["n_tasks"] for s in common])
                ea, eb = float((va * n_a).sum()), float((vb * n_b).sum())
                diff = va - vb
                dmu, dlo, dhi = boot_ci(diff, seed=stable_seed(load, burst, a, b))
                row = {"load": load, "burst": burst, "comparison": f"{a}_vs_{b}",
                       "diff_mean": dmu, "diff_lo": dlo, "diff_hi": dhi,
                       "events_a": ea, "events_b": eb, "p_raw": "", "p_holm": "", "note": ""}
                if ea < 5 or eb < 5:
                    n_tot = int(n_a.sum())
                    row["note"] = f"零/稀疏事件：跳过检验；上界≈3/n={3.0/max(n_tot,1):.4f}"
                else:
                    try:
                        _, p = wilcoxon(va, vb, zero_method="wilcox", alternative="two-sided")
                        row["p_raw"] = p
                    except ValueError:
                        row["note"] = "全零差值：跳过检验"
                tests.append(row)
    # 检验族固定为全部 tests（7×2 格 × 3 比较 = 42）；跳过的检验按 p=1 占位
    pvals = [t["p_raw"] if t["p_raw"] != "" else 1.0 for t in tests]
    adj = holm(np.array(pvals))
    for t, p in zip(tests, adj):
        if t["p_raw"] != "":
            t["p_holm"] = float(p)

    # 落盘
    ps_keys = ["load", "burst", "policy", "seed"] + keys
    with open(os.path.join(out_dir, "per_seed.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=ps_keys, extrasaction="ignore"); w.writeheader()
        for r in per_seed: w.writerow(r)
    with open(os.path.join(out_dir, "agg.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys())); w.writeheader(); w.writerows(agg_rows)
    with open(os.path.join(out_dir, "tests_holm.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(tests[0].keys())); w.writeheader(); w.writerows(tests)

    # 控制台摘要：每格 PPO vs 基线 L1
    print("\n== L1 违约率（mean [95%CI]） ==")
    for load in loads:
        for burst in bursts:
            cells = []
            for pol in ["static_rule", "edf", "greedy_ept", "ppo"]:
                r = next(x for x in agg_rows if x["load"] == load and x["burst"] == burst and x["policy"] == pol)
                cells.append(f"{pol}={r['viol_L1_mean']:.3f}[{r['viol_L1_lo']:.3f},{r['viol_L1_hi']:.3f}]")
            print(f"load={load} burst={burst}: " + " | ".join(cells))
    print("\n== 检验族（配对 Wilcoxon，Holm 校正） ==")
    for t in tests:
        if t["comparison"] == "ppo_vs_greedy_ept":
            print(f"load={t['load']} burst={t['burst']} ppo-greedy diff={t['diff_mean']:+.4f} "
                  f"[{t['diff_lo']:+.4f},{t['diff_hi']:+.4f}] p_holm={t['p_holm']} {t['note']}")
    metadata = {
        "script": "evaluate_all.py", "args": vars(args),
        "loads": loads, "bursts": bursts, "seeds": seeds,
        "n_seeds": len(seeds), "model": os.path.abspath(args.model),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": " ".join(sys.argv),
        "core_sha256": C.core_sha256(), "code_sha256": C.code_sha256(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
        **C.formal_meta(),
    }
    json.dump(metadata, open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n产出 -> {out_dir}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
