# -*- coding: utf-8 -*-
"""arm1b-rate + EMA 组合臂（2026-12-05，零训练成本）。

对照：arm1 裸贪心 / arm1b-rate / arm1b-rate+EMA / arm2 受限重训 PPO。
arm1/arm2 逐种子值从 three_arm_multi.csv 读取，保证同协议。
用法：python combo_arm.py --three-csv ../results/20261205_1534_three_arm_multi/three_arm_multi.csv
"""
import argparse
import csv
import json
import os
import time

import numpy as np

import config as C
from generator import generate
from env import Simulator
from metrics import summarize
from load_view import LoadView
from delay_policies import make_delay_ema_greedy

LOADS = [2.5, 3.0, 3.5]
DELAY = 5.0
NOISE = 0.3


def run_arm(tasks, policy, delay=DELAY, noise=NOISE, seed=0):
    sim = Simulator()
    view = LoadView(delay, noise, seed)
    recs, _ = sim.run(tasks, policy, load_view=view)
    return summarize(recs)


def load_three_arm(path):
    base = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            key = (round(float(r["load"]), 2), int(r["seed"]))
            base[key] = (float(r["arm1_L1"]), float(r["arm2_L1"]))
    return base


def check_three_arm_meta(path: str):
    meta_path = os.path.join(os.path.dirname(os.path.abspath(path)), "metadata.json")
    if not os.path.isfile(meta_path):
        raise SystemExit(f"three_arm metadata.json 不存在: {meta_path}")
    meta = json.load(open(meta_path, encoding="utf-8"))
    cur = C.formal_meta()
    for k in ("profile", "output_mode", "deadline_rule", "deadline_min_factor",
              "calib_sha256"):
        if meta.get(k) != cur.get(k):
            raise SystemExit(f"three_arm CSV 协议不一致: {k}: csv={meta.get(k)!r} 当前={cur.get(k)!r}")
    if meta.get("core_sha256") != C.core_sha256():
        raise SystemExit("three_arm CSV core_sha256 与当前核心代码不一致")
    args = meta.get("args", {})
    if args.get("delay") != DELAY or args.get("noise") != NOISE:
        raise SystemExit(f"three_arm delay/noise={args.get('delay')}/{args.get('noise')} != {DELAY}/{NOISE}")
    if sorted(meta.get("loads", [])) != sorted(LOADS):
        raise SystemExit("three_arm load 格点不一致")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--three-csv", required=True)
    ap.add_argument("--seeds", type=int, default=30)
    args = ap.parse_args()

    check_three_arm_meta(args.three_csv)
    base = load_three_arm(args.three_csv)
    run_id = time.strftime("%Y%m%d_%H%M") + "_combo_arm"
    out_dir = os.path.join("..", "results", run_id)
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    t0 = time.time()
    for load in LOADS:
        for seed in range(1, args.seeds + 1):
            tasks = generate(seed, load_mult=load, burst_mult=3.0)
            m = run_arm(tasks, make_delay_ema_greedy(DELAY), seed=seed + 500)
            arm1, arm2 = base[(round(load, 2), seed)]
            rows.append({"load": load, "seed": seed,
                         "arm1_L1": arm1, "arm2_L1": arm2,
                         "combo_L1": m["viol_L1"], "combo_L2": m["viol_L2"],
                         "combo_energy": m["energy"]})
        print(f"load={load} done ({time.time()-t0:.0f}s)", flush=True)

    csv_path = os.path.join(out_dir, "combo_arm.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    print("\n== 组合臂汇总（30 种子均值） ==")
    summary = {}
    for load in LOADS:
        sub = [r for r in rows if r["load"] == load]
        s = {k: float(np.mean([r[k] for r in sub])) for k in sub[0] if k not in ("load", "seed")}
        summary[load] = s
        print(f"load={load}: arm1={s['arm1_L1']:.4f} combo={s['combo_L1']:.4f} arm2={s['arm2_L1']:.4f}")
        print(f"   arm1−combo={s['arm1_L1']-s['combo_L1']:+.4f}  combo−arm2={s['combo_L1']-s['arm2_L1']:+.4f}")
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nCSV -> {csv_path}")


if __name__ == "__main__":
    main()
