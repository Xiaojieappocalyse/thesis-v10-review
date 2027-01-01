# -*- coding: utf-8 -*-
"""toy 场景一键跑：7 基线 × 5 种子，汇总指标 → CSV + 图 + 可行性检查。

用法：cd sim && python run_toy.py [--ukdale]
"""
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from generator import generate
from env import Simulator, service_time, transmit_time
from policies import make_policies, QUEUE_ORDER
from metrics import summarize
from log_utils import setup_logging

SEEDS = [1, 2, 3, 4, 5]
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
logger = setup_logging("run_toy", os.path.join(BASE, "logs"))



def feasibility_check():
    logger.info("时延等级可行性检查（单任务、并发=1、传输+prefill+decode）")
    ok = True
    for key, cfg in C.TASK_TYPES.items():
        from types import SimpleNamespace
        fake = SimpleNamespace(data_bytes=cfg.data_bytes[1], tf1=0.75, tf2=0.75, cloud_net=0.5)  # 与生成器最小可行口径一致
        dmins = []
        for layer in ("edge1", "edge2", "cloud"):
            if layer == "cloud":
                d = (transmit_time(fake, layer) + cfg.input_tokens[1] / C.cloud_prefill_tps(cfg.key)
                     + cfg.output_tokens[1] * C.cloud_decode_table(cfg.key)[1] * C.CLOUD_OUTPUT_MULT
                     + 2 * C.WAN_RTT + 0.5)
            else:
                d = (transmit_time(fake, layer) + cfg.input_tokens[1] / C.EDGE_PREFILL_TPS[layer]
                     + cfg.output_tokens[1] * C.EDGE_DECODE_TABLE[layer][1])
            dmins.append(d)
        best = min(dmins + ([C.LOCAL_RULE_LATENCY] if cfg.local_rule_ok else []))
        status = "PASS" if best <= cfg.deadline_range[0] else "WARN"
        if status == "WARN":
            ok = False
        logger.info(f"{cfg.name:6s} 最小可行时延={best:5.2f}s  deadline下界={cfg.deadline_range[0]:4.1f}s  {status}")
    logger.info("结论：%s", "全部等级下界可达" if ok else "存在等级下界不可达，需调整参数或等级")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ukdale", action="store_true", help="用 UK-DALE house_2 形态（默认合成双峰）")
    args = ap.parse_args()

    feasibility_check()

    logger.info("7 基线 × 5 种子")
    results = {}
    for name, qorder in QUEUE_ORDER.items():
        rows = []
        for seed in SEEDS:
            tasks = generate(seed, use_ukdale=args.ukdale)
            sim = Simulator(queue_order=qorder)
            pols = make_policies(seed)
            records, util = sim.run(tasks, pols[name])
            m = summarize(records)
            m.update(util)
            rows.append(m)
        agg = {}
        for k in rows[0]:
            vals = [r[k] for r in rows]
            agg[k] = (float(np.mean(vals)), float(np.std(vals)))
        results[name] = agg
        logger.info(f"{name:16s} L1违约={agg['viol_L1'][0]:.3f}  L2违约={agg['viol_L2'][0]:.3f}  "
              f"L1时延={agg['lat_L1'][0]:6.2f}s  加权超期={agg['tard'][0]:6.2f}  边缘利用率={agg['edge1_util'][0]:.2f}")

    # CSV
    csv_path = os.path.join(BASE, "toy_results.csv")
    keys = list(next(iter(results.values())).keys())
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["policy"] + keys)
        for name, agg in results.items():
            w.writerow([name] + [f"{agg[k][0]:.4f}±{agg[k][1]:.4f}" for k in keys])
    logger.info(f"\nCSV -> {csv_path}")

    # 图 1：违约率
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = list(results)
    x = np.arange(len(names))
    w = 0.38
    for i, l in enumerate(("L1", "L2")):
        means = [results[p][f"viol_{l}"][0] for p in names]
        stds = [results[p][f"viol_{l}"][1] for p in names]
        ax.bar(x + (i - 0.5) * w, means, w, yerr=stds, capsize=3,
               label=C.LEVELS[l]["name"])
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("违约率")
    ax.set_title("分级时延违约率：7 基线对比（toy, 5 seeds）")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p1 = os.path.join(BASE, "toy_violation.png")
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # 图 2：P95
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, k in enumerate(("alarm", "inspection", "qa")):
        means = [results[p][f"p95_{k}"][0] for p in names]
        ax.bar(x + (i - 1) * 0.27, means, 0.27, label=C.TASK_TYPES[k].name)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("P95 端到端时延 (s)")
    ax.set_title("P95 时延：7 基线 × 任务类型（toy, 5 seeds）")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p2 = os.path.join(BASE, "toy_p95.png")
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    logger.info(f"图 -> {p1}\n图 -> {p2}")


if __name__ == "__main__":
    main()
