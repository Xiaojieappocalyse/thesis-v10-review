# -*- coding: utf-8 -*-
"""三臂结论汇总：预配对 Wilcoxon + bootstrap CI + 相对效应 + L2/能耗（2026-11-30）。

输入：results/<run_id>/three_arm.csv（由 three_arm.py 生成）
输出：控制台表 + Markdown 汇总（供开题/论文引用）
用法：python analyze_three_arm.py --csv ../results/20261130_1416_three_arm/three_arm.csv
"""
import argparse
import csv
import hashlib
import io
import json
import os

import numpy as np
from scipy.stats import wilcoxon

import config as C

from three_arm import boot_ci

LOADS = [2.5, 3.0, 3.5]


def stable_seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:7], 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    meta_path = os.path.join(os.path.dirname(os.path.abspath(args.csv)), "metadata.json")
    if not os.path.isfile(meta_path):
        raise SystemExit(f"three_arm metadata.json 不存在: {meta_path}")
    meta = json.load(open(meta_path, encoding="utf-8"))
    if meta.get("script") != "three_arm.py":
        raise SystemExit("输入不是 three_arm.py 的结果目录")
    if meta.get("profile") != "v11" or meta.get("calib_sha256") != C.CALIB_SHA256:
        raise SystemExit("three_arm metadata 的 profile/calib 与当前不一致")
    if meta.get("core_sha256") != C.core_sha256():
        raise SystemExit("three_arm metadata 的 core_sha256 与当前核心代码不一致")

    rows = list(csv.DictReader(io.open(args.csv, encoding="utf-8-sig")))
    for r in rows:
        for k in list(r.keys()):
            r[k] = float(r[k])

    lines = ["# 三臂结论汇总（Wilcoxon 预配对 + CI + 相对效应）", "",
             f"> 数据：`{os.path.relpath(args.csv)}`（30 评估种子 × load{{2.5,3,3.5}}×burst3，v7r 受限重训模型）", ""]

    for load in LOADS:
        sub = [r for r in rows if r["load"] == load]
        lines += [f"## load {load}×", "",
                  "| 指标 | arm0 完美贪心 | arm1 受限贪心 | arm2 受限 PPO |", "|---|---|---|---|"]
        for key, label in (("L1", "L1 违约率"), ("L2", "L2 违约率"),
                           ("energy", "能耗(J)")):
            cells = []
            for arm in ("arm0", "arm1", "arm2"):
                vals = [r[f"{arm}_{key}"] for r in sub]
                m, lo, hi = boot_ci(vals, seed=stable_seed(load, arm, key))
                cells.append(f"{m:.3f} [{lo:.3f}, {hi:.3f}]")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")

        a1 = np.array([r["arm1_L1"] for r in sub])
        a2 = np.array([r["arm2_L1"] for r in sub])
        diff = a1 - a2
        d_m, d_lo, d_hi = boot_ci(diff, seed=stable_seed(load))
        # 预配对 Wilcoxon（双侧 + 单侧方向）
        try:
            stat, p_two = wilcoxon(a1, a2, zero_method="wilcox", alternative="two-sided")
            _, p_greater = wilcoxon(a1, a2, zero_method="wilcox", alternative="greater")
        except ValueError as exc:  # 全零差
            stat, p_two, p_greater = float("nan"), 1.0, 1.0
        rel = (a1.mean() - a2.mean()) / a1.mean() * 100 if a1.mean() > 0 else float("nan")
        lines += ["", f"- arm1−arm2 = **{d_m:+.4f}** [{d_lo:+.4f}, {d_hi:+.4f}]（逐种子配对 bootstrap）",
                  f"- Wilcoxon 符号秩：W={stat:.1f}，双侧 p={p_two:.2e}，单侧(greater) p={p_greater:.2e}",
                  f"- 相对降低（arm1→arm2）：**{rel:.1f}%**", ""]

    io.open(args.out, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))
    print(f"\n汇总 -> {args.out}")


if __name__ == "__main__":
    main()
