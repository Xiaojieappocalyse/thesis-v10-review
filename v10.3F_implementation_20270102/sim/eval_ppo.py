# -*- coding: utf-8 -*-
"""PPO 策略评估：放入真实事件驱动仿真，与基线同种子对比（→ 第 5 章）。

用法：python eval_ppo.py [--model models/ppo_v0.zip]
输出：results/<run_id>/eval.csv + eval_viol.png
"""
import argparse
import csv
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sb3_contrib import MaskablePPO

import config as C
from generator import generate
from env import Simulator
from policies import make_policies, QUEUE_ORDER
from metrics import summarize
from log_utils import setup_logging
from obs_view import OBS_VERSION, build_obs_vector

SIM_DIR = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(SIM_DIR)
logger = setup_logging("eval_ppo", os.path.join(BASE, "logs"))
SEEDS = [1, 2, 3, 4, 5]
LOADS = [1.0, 2.0, 3.0]
BURSTS = [1.0, 3.0]
BASELINES = ["static_rule", "greedy_ept", "greedy_energy", "edf", "all_edge"]


def build_obs(task, edges, cloud, mask_tf=False):
    """事件仿真侧 18 维观测（与 gym_env / obs_view 同一实现）。"""
    feats = {p.layer: p.feat(task.arrival) for p in list(edges) + [cloud]}
    progress = task.arrival / (C.SIM_HOURS * 3600.0)
    return build_obs_vector(task, feats, mask_tf=mask_tf, progress=progress)


def make_ppo_policy(model):
    """事件仿真的 choose_layer(task, edges, cloud)。

    模型必须带 obs_meta（obs_version=18b）；缺失或版本不符直接报错，
    避免用 v10/18a 模型评估 v11 观测。
    """
    meta = getattr(model, "obs_meta", None)
    if meta is None or meta.get("obs_version") != OBS_VERSION:
        raise RuntimeError(
            f"模型 {getattr(model, '_zip_path', '?')} 的 obs 元数据缺失或版本不符："
            f"{meta!r}；需要 obs_version={OBS_VERSION!r}")

    def choose(task, edges, cloud):
        obs = build_obs(task, edges, cloud, mask_tf=bool(meta["mask_tf"]))
        mask = np.array([bool(task.local_rule_ok), True, True, True])
        action, _ = model.predict(obs, action_masks=mask, deterministic=True)
        return ("local", "edge1", "edge2", "cloud")[int(action)]
    return choose


def main():
    raise SystemExit("eval_ppo.main 已退役：M1 用 evaluate_all.py，M2 用 three_arm.py / zero_shot_eval.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(SIM_DIR, "models", "ppo_v0.zip"))
    args = ap.parse_args()
    model = MaskablePPO.load(args.model)
    ppo_choose = make_ppo_policy(model)

    run_id = time.strftime("%Y%m%d_%H%M") + "_eval_ppo"
    out_dir = os.path.join(BASE, "results", run_id)
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    all_pols = BASELINES + ["ppo"]
    for load in LOADS:
        for burst in BURSTS:
            for pol in all_pols:
                per = []
                for seed in SEEDS:
                    tasks = generate(seed, load_mult=load, burst_mult=burst)
                    pols = make_policies(seed)
                    sim = Simulator(queue_order=QUEUE_ORDER.get(pol, "fifo"))
                    choose = ppo_choose if pol == "ppo" else pols[pol]
                    records, util = sim.run(tasks, choose)
                    m = summarize(records)
                    m.update(util)
                    per.append(m)
                agg = {k: (float(np.mean([r[k] for r in per])), float(np.std([r[k] for r in per]))) for k in per[0]}
                rows.append({"load": load, "burst": burst, "policy": pol, **agg})
                logger.info(f"load={load:.0f}x burst={burst:.0f}x {pol:14s} "
                      f"L1违约={agg['viol_L1'][0]:.3f}  L2违约={agg['viol_L2'][0]:.3f}  "
                      f"L1时延={agg['lat_L1'][0]:6.2f}s  tard={agg['tard'][0]:6.2f}  能耗={agg['energy'][0]:8.1f}J")

    keys = ["viol_L1", "viol_L2", "lat_L1", "tard", "energy", "edge1_util", "edge2_util", "cloud_util"]
    with open(os.path.join(out_dir, "eval.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["load", "burst", "policy"] + keys)
        for r in rows:
            w.writerow([r["load"], r["burst"], r["policy"]] + [f"{r[k][0]:.4f}" for k in keys])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, burst in zip(axes, BURSTS):
        for pol in all_pols:
            xs, ys = [], []
            for load in LOADS:
                r = next(x for x in rows if x["load"] == load and x["burst"] == burst and x["policy"] == pol)
                xs.append(load); ys.append(r["viol_L1"][0])
            ax.plot(xs, ys, marker="o", label=pol)
        ax.set_title(f"突发 {burst:.0f}×")
        ax.set_xlabel("负载倍数"); ax.set_ylabel("L1 违约率")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("PPO vs 基线：L1 违约率（事件仿真复验，5 seeds）")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "eval_viol.png"), dpi=150)
    logger.info(f"\n产出 -> {out_dir}")


if __name__ == "__main__":
    main()
