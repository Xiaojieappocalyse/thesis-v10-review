# -*- coding: utf-8 -*-
"""v0.9 结果自动汇总：读取 v8 流水线三个结果目录，生成 markdown 表格。

用法（在 sim/ 下）：python report_v9_tables.py
输出：../results/v9_tables_<时间>.md
"""
import argparse
import csv
import glob
import hashlib
import io
import json
import math
import os
import time

import numpy as np
from scipy.stats import wilcoxon

import config as C

POLICIES = ["ppo", "greedy_ept", "static_rule", "edf", "all_edge",
            "nearest_feasible", "all_cloud", "greedy_energy", "random"]


def stable_seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:7], 16)


def check_meta(d: str):
    meta = json.load(open(os.path.join(d, "metadata.json"), encoding="utf-8"))
    if meta.get("profile") != "v11":
        raise SystemExit(f"{d}: profile={meta.get('profile')!r}, 需要 v11")
    if meta.get("calib_sha256") != C.CALIB_SHA256:
        raise SystemExit(f"{d}: calib_sha256 与当前标定不一致")
    if meta.get("core_sha256") != C.core_sha256():
        raise SystemExit(f"{d}: core_sha256 与当前核心代码不一致")


def latest(prefix):
    dirs = sorted(glob.glob(os.path.join("..", "results", f"*_{prefix}")), key=os.path.getmtime)
    if not dirs:
        return None
    return dirs[-1]


def read_csv(path):
    with io.open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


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
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def fmt_p(p):
    try:
        p = float(p)
    except (TypeError, ValueError):
        return "-"
    if p < 1e-3:
        return f"{p:.1e}"
    return f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--held", required=True)
    a = ap.parse_args()
    dev_dir, arm_dir, held_dir = a.dev, a.arm, a.held
    for d in (dev_dir, arm_dir, held_dir):
        check_meta(d)
    def ready(d, fn):
        return d and os.path.isfile(os.path.join(d, fn))
    if not ready(dev_dir, "agg.csv"): dev_dir = None
    if not ready(arm_dir, "three_arm_multi.csv"): arm_dir = None
    if not ready(held_dir, "agg.csv"): held_dir = None
    out = [f"# v0.9 结果表（自动汇总 {time.strftime('%Y-%m-%d %H:%M')}）\n"]
    out.append(f"- dev: `{dev_dir}`\n- three_arm: `{arm_dir}`\n- heldout: `{held_dir}`\n")

    # ---------- A. 开发集主表 ----------
    if dev_dir:
        agg = read_csv(os.path.join(dev_dir, "agg.csv"))
        grids = sorted({(float(r["load"]), float(r["burst"])) for r in agg})
        out.append("\n## A. 开发集 L1 违约率（30 评估种子均值）\n")
        out.append("| load | burst | " + " | ".join(POLICIES) + " |")
        out.append("|" + "---|" * (2 + len(POLICIES)))
        for load, burst in grids:
            cells = []
            for pol in POLICIES:
                r = next(x for x in agg if float(x["load"]) == load and float(x["burst"]) == burst and x["policy"] == pol)
                cells.append(f"{float(r['viol_L1_mean'])*100:.2f}%")
            out.append(f"| {load:g} | {burst:g} | " + " | ".join(cells) + " |")

        # ---------- B. 检验族 ----------
        tests = read_csv(os.path.join(dev_dir, "tests_holm.csv"))
        out.append("\n## B. 检验族（配对 Wilcoxon + Holm，L1）\n")
        out.append("| load | burst | 比较 | 差值(pp) | 95%CI(pp) | p_holm | 备注 |")
        out.append("|---|---|---|---|---|---|---|")
        n_sig = 0
        for t in tests:
            dm, lo, hi = float(t["diff_mean"]) * 100, float(t["diff_lo"]) * 100, float(t["diff_hi"]) * 100
            ph = t["p_holm"]
            try:
                sig = float(ph) < 0.05 and (lo > 0 or hi < 0)
            except (TypeError, ValueError):
                sig = False
            n_sig += int(sig)
            out.append(f"| {float(t['load']):g} | {float(t['burst']):g} | {t['comparison']} | "
                       f"{dm:+.2f} | [{lo:+.2f},{hi:+.2f}] | {fmt_p(ph)} | {t['note']} |")
        out.append(f"\n**Holm 显著（p<0.05 且 CI 不含 0）的检验数：{n_sig}/{len(tests)}**\n")

    # ---------- C. 三臂多种子 ----------
    if arm_dir:
        rows = read_csv(os.path.join(arm_dir, "three_arm_multi.csv"))
        loads = sorted({float(r["load"]) for r in rows})
        out.append("\n## C. 三臂（受限 5s/±30%，5 训练种子×30 评估种子）\n")
        out.append("| load | arm0 完美贪心 | arm1 受限贪心 | arm2 受限 PPO | arm1−arm2 | Wilcoxon p | 符号检验 p | 相对降低 | arm2 能耗 | arm1 能耗 | arm2 L2 | arm1 L2 | 跨训练种子 sd |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for load in loads:
            sub = [r for r in rows if float(r["load"]) == load]
            stats = {}
            for arm in ("arm0", "arm1", "arm2"):
                stats[arm] = boot_ci([float(r[f"{arm}_L1"]) for r in sub],
                                     seed=stable_seed(load, arm))
            d = [float(r["arm1_L1"]) - float(r["arm2_L1"]) for r in sub]
            dmu, dlo, dhi = boot_ci(d, seed=int(load * 10) + 7)
            try:
                _, pw = wilcoxon([float(r["arm1_L1"]) for r in sub], [float(r["arm2_L1"]) for r in sub], zero_method="wilcox")
            except ValueError:
                pw = float("nan")
            ps = sign_test(d)
            rel = dmu / np.mean([float(r["arm1_L1"]) for r in sub]) * 100
            sd = float(np.mean([float(r["arm2_L1_sd"]) for r in sub]))
            e2 = float(np.mean([float(r["arm2_energy"]) for r in sub]))
            e1 = float(np.mean([float(r["arm1_energy"]) for r in sub]))
            l2_2 = float(np.mean([float(r["arm2_L2"]) for r in sub]))
            l2_1 = float(np.mean([float(r["arm1_L2"]) for r in sub]))
            out.append(f"| {load:g} | {stats['arm0'][0]*100:.2f}% | {stats['arm1'][0]*100:.2f}% | {stats['arm2'][0]*100:.2f}% | "
                       f"{dmu*100:+.2f}pp [{dlo*100:+.2f},{dhi*100:+.2f}] | {fmt_p(pw)} | {fmt_p(ps)} | {rel:.1f}% | "
                       f"{e2:.1f}J | {e1:.1f}J | {l2_2*100:.2f}% | {l2_1*100:.2f}% | {sd*100:.2f}pp |")
        # 逐模型均值
        out.append("\n**逐训练种子模型 arm2 L1（每格均值）：**\n")
        mcols = [c for c in rows[0].keys() if c.startswith("arm2_L1_m")]
        out.append("| load | " + " | ".join(f"模型{i}" for i in range(len(mcols))) + " |")
        out.append("|---|" + "---|" * len(mcols))
        for load in loads:
            sub = [r for r in rows if float(r["load"]) == load]
            out.append(f"| {load:g} | " + " | ".join(f"{np.mean([float(r[c]) for r in sub])*100:.2f}%" for c in mcols) + " |")
        # 包络敏感性
        sens_cols = [c for c in rows[0].keys() if c.startswith("arm1_d")]
        out.append("\n**arm1 观测延迟敏感性（描述性）：**\n")
        out.append("| load | " + " | ".join(c.replace("arm1_d", "delay=").replace("_L1", "s") for c in sens_cols) + " |")
        out.append("|---|" + "---|" * len(sens_cols))
        for load in loads:
            sub = [r for r in rows if float(r["load"]) == load]
            out.append(f"| {load:g} | " + " | ".join(f"{np.mean([float(r[c]) for r in sub])*100:.2f}%" for c in sens_cols) + " |")

    # ---------- D. held-out ----------
    if held_dir:
        agg = read_csv(os.path.join(held_dir, "agg.csv"))
        grids = sorted({(float(r["load"]), float(r["burst"])) for r in agg})
        out.append("\n## D. held-out（未调参场景，种子 31–60）\n")
        out.append("| load | burst | " + " | ".join(POLICIES) + " |")
        out.append("|" + "---|" * (2 + len(POLICIES)))
        for load, burst in grids:
            cells = []
            for pol in POLICIES:
                r = next(x for x in agg if float(x["load"]) == load and float(x["burst"]) == burst and x["policy"] == pol)
                cells.append(f"{float(r['viol_L1_mean'])*100:.2f}%")
            out.append(f"| {load:g} | {burst:g} | " + " | ".join(cells) + " |")
        out.append("\n> 预注册写“与开发集 2.5×/3.5× 格对照”，但开发网格实际无 3.5×（2.5、3、4、5）；"
                   "held-out 2.7 对照 2.5/3，3.5 对照 3/4，属实现偏差，如实记录。\n")

    text = "\n".join(out)
    path = os.path.join("..", "results", f"v9_tables_{time.strftime('%Y%m%d_%H%M')}.md")
    io.open(path, "w", encoding="utf-8").write(text)
    print(text)
    print("\n->", path)


if __name__ == "__main__":
    main()
