# -*- coding: utf-8 -*-
"""奖励/obs 变体对照（2026-12-05，诊断用，3 负载 × 10 种子）。

对照：
- v8：19 维、统一 −1（旧基线）
- v10base：18 维、统一 −1（隔离“删 needs_cloud”的影响）
- v10：18 维、L1 违约 −2（penalty k=2）
- v10k5：18 维、L1 违约 −5（penalty k=5）
- v10whole：18 维、L1 全奖励 ×2（whole k=2）
用法：python variant_compare.py
"""
import os

import numpy as np
from sb3_contrib import MaskablePPO

from eval_ppo import make_ppo_policy
from evaluate_all import run_policy

MODELS = [
    ("v8", "models/ppo_v8.zip"),
    ("v10base", "models/ppo_v10base.zip"),
    ("v10k2", "models/ppo_v10.zip"),
    ("v10k5", "models/ppo_v10k5.zip"),
    ("v10whole", "models/ppo_v10whole.zip"),
]
LOADS = [2.5, 3.0, 4.0]
SEEDS = range(1, 11)


def main():
    for tag, path in MODELS:
        if not os.path.isfile(path):
            print(f"{tag}: MISSING {path}", flush=True)
            continue
        pol = make_ppo_policy(MaskablePPO.load(path))
        for load in LOADS:
            l1, l2, en = [], [], []
            for seed in SEEDS:
                m = run_policy("ppo", pol, load, 3.0, seed)
                l1.append(m["viol_L1"]); l2.append(m["viol_L2"]); en.append(m["energy"])
            print(f"{tag:9s} load={load}: L1={np.mean(l1):.4f} L2={np.mean(l2):.4f} E={np.mean(en):.1f}J", flush=True)


if __name__ == "__main__":
    main()
