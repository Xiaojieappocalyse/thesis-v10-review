# -*- coding: utf-8 -*-
"""动作一致率 + 0.05 下限可解码性审计（回应 GLM/DS 检查点评审）。

设计（机制分析，不进显著性主链）：
- 场景同三臂：load {2.5,3,3.5}×burst 3，30 评估种子，同 trace；
- arm0 完美贪心轨迹逐任务记录**真实负载桶**（全空/有负载/饱和）；
- arm1（受限贪心 5s/±30%）与 arm2（5 个受限 PPO 模型）分别跑，按任务索引对齐动作；
- 分层一致率按 arm0 同一任务索引的真实桶统计；“arm1 出错处”= arm1 动作 ≠ arm0 的子集；
- 0.05 审计：统计观测 min_avail≈0.05 的次数与快照全空次数，核查下限可解码性。
- 口径说明：不同策略轨迹会分叉，索引对齐是近似机制证据，不作显著性结论。

输出：results/<run_id>/action_agreement.csv + 控制台表。
"""
import argparse
import csv
import math
import os
import time

import numpy as np
from sb3_contrib import MaskablePPO

import config as C
from generator import generate
from env import Simulator
from policies import make_policies
from load_view import LoadView
from eval_ppo import make_ppo_policy

LOADS = [2.5, 3.0, 3.5]
BURST = 3.0
SEEDS = list(range(1, 31))
MODELS = [f"models/ppo_v8r_{s}.zip" for s in (42, 43, 44, 45, 46)]
SLOTS = {"edge1": C.EDGE_SLOTS[0], "edge2": C.EDGE_SLOTS[1], "cloud": C.CLOUD_SLOTS}


class AuditView(LoadView):
    def __init__(self, delay_s, noise, seed):
        super().__init__(delay_s, noise, seed)
        self.last_obs = {}
        self.last_true = {}

    def query(self, now):
        out = super().query(now)
        tq = now - self.delay_s
        chosen = None
        for t, s in reversed(self.hist):
            if t <= tq:
                chosen = s
                break
        if chosen is None:
            chosen = self.hist[0][1] if self.hist else {}
        self.last_true = chosen
        self.last_obs = out
        return out


def true_bucket(edges, cloud):
    """_Pool 真实状态分桶（arm0 轨迹）。"""
    pools = list(edges) + [cloud]
    busy = {p.layer: p.busy_count() for p in pools}
    pend = {p.layer: len(p.pending) for p in pools}
    if all(busy[k] == 0 and pend[k] == 0 for k in busy):
        return "idle"
    if any(busy[k] >= SLOTS[k] for k in busy):
        return "saturated"
    return "loaded"


def run_traced(tasks, policy, view=None, buckets=False):
    """返回 (动作列表, 桶列表或 None, 审计计数)。"""
    actions, bs = [], []
    audit = {"floor_hits": 0, "idle_snap": 0, "obs_busy_zero": 0, "n": 0}

    def choose(task, edges, cloud):
        act = policy(task, edges, cloud)
        actions.append(act)
        audit["n"] += 1
        if buckets:
            bs.append(true_bucket(edges, cloud))
        if view is not None and view.last_obs:
            vals = [ma for (_b, _p, ma) in view.last_obs.values()]
            audit["floor_hits"] += int(any(abs(float(v) - 0.05) < 1e-9 for v in vals))
            if view.last_true and all(abs(float(b)) < 1e-9 and abs(float(p)) < 1e-9
                                      for b, p, _ in view.last_true.values()):
                audit["idle_snap"] += 1
                if all(abs(float(b)) < 1e-9 for b, _p, _ma in view.last_obs.values()):
                    audit["obs_busy_zero"] += 1
        return act

    Simulator().run(tasks, choose, load_view=view)
    return actions, (bs if buckets else None), audit


def nanmean(v):
    v = [x for x in v if not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--quick", action="store_true", help="冒烟：1 个负载 × 2 种子")
    args = ap.parse_args()
    model_paths = [x.strip() for x in args.models.split(",") if x.strip()]
    loads = [LOADS[0]] if args.quick else LOADS
    seeds = SEEDS[:2] if args.quick else SEEDS
    ppos = [make_ppo_policy(MaskablePPO.load(p)) for p in model_paths]
    out_dir = os.path.join("..", "results", time.strftime("%Y%m%d_%H%M") + "_action_agreement")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    total = {"n": 0, "floor_hits": 0, "idle_snap": 0, "obs_busy_zero": 0}
    t0 = time.time()
    for load in loads:
        for seed in seeds:
            tasks = generate(seed, load_mult=load, burst_mult=BURST)
            pols = make_policies(seed)

            a0, buckets, _ = run_traced(tasks, pols["greedy_ept"], None, buckets=True)
            v1 = AuditView(5.0, 0.3, seed + 500)
            a1, _, au = run_traced(tasks, pols["greedy_ept"], v1)
            for k in total:
                total[k] += au[k]

            for mi, ppo in enumerate(ppos):
                v2 = AuditView(5.0, 0.3, seed + 1000)
                a2, _, _ = run_traced(tasks, ppo, v2)
                n = min(len(a0), len(a1), len(a2))
                agree_21 = np.mean([a2[i] == a1[i] for i in range(n)])
                agree_20 = np.mean([a2[i] == a0[i] for i in range(n)])
                agree_10 = np.mean([a1[i] == a0[i] for i in range(n)])
                err = [i for i in range(n) if a1[i] != a0[i]]
                agree_21_err = np.mean([a2[i] == a1[i] for i in err]) if err else float("nan")
                strata = {}
                for b in ("idle", "loaded", "saturated"):
                    idx = [i for i in range(n) if buckets[i] == b]
                    strata[b] = (np.mean([a2[i] == a1[i] for i in idx]) if idx else float("nan"), len(idx))
                rows.append({"load": load, "seed": seed, "model": mi, "n": n,
                             "agree_21": agree_21, "agree_20": agree_20, "agree_10": agree_10,
                             "agree_21_on_arm1err": agree_21_err, "n_arm1err": len(err),
                             **{f"agree21_{k}": v[0] for k, v in strata.items()},
                             **{f"n_{k}": v[1] for k, v in strata.items()}})
        print(f"load={load} done ({time.time()-t0:.0f}s)", flush=True)

    path = os.path.join(out_dir, "action_agreement.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    print("\n| 指标 | mean ± sd |")
    print("|---|---|")
    for key, label in [("agree_21", "arm2 vs arm1 总一致率"), ("agree_20", "arm2 vs arm0"),
                       ("agree_10", "arm1 vs arm0"), ("agree_21_on_arm1err", "arm1 出错处 arm2≡arm1"),
                       ("agree21_idle", "空桶内 arm2≡arm1"), ("agree21_loaded", "有负载桶内 arm2≡arm1"),
                       ("agree21_saturated", "饱和桶内 arm2≡arm1")]:
        vals = [r[key] for r in rows if not (isinstance(r[key], float) and math.isnan(r[key]))]
        mu, sd = np.mean(vals), np.std(vals)
        print(f"| {label} | {mu*100:.1f}% ± {sd*100:.1f}pp |")
    print(f"\n0.05 审计：arm1 决策 {total['n']} 次，观测值≈0.05 出现 {total['floor_hits']} 次；"
          f"快照全空 {total['idle_snap']} 次，其中观测 busy 全为 0 的比例 "
          f"{total['obs_busy_zero']/max(total['idle_snap'],1)*100:.1f}%")
    print(f"arm1 与 arm0 平均分歧任务数：{np.mean([r['n_arm1err'] for r in rows]):.0f} / "
          f"{np.mean([r['n'] for r in rows]):.0f}")
    print("->", path)


if __name__ == "__main__":
    main()
