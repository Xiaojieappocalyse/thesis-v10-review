# -*- coding: utf-8 -*-
"""核算 5× 负载下 L1 违约率的分任务构成（用于回答“巡检 P95 超 deadline 与总 L1 违约率是否矛盾”）。"""
import csv
import os

import numpy as np
from sb3_contrib import MaskablePPO

from eval_ppo import make_ppo_policy
from generator import generate
from env import Simulator

SIM = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(SIM, "models", "ppo_v10base.zip")
OUT = os.path.join(SIM, "..", "results", "20261205_l1_breakdown.csv")

model = MaskablePPO.load(MODEL)
choose = make_ppo_policy(model)

rows = []
for seed in range(1, 31):
    tasks = generate(seed, load_mult=5.0, burst_mult=3.0)
    sim = Simulator(queue_order="fifo")
    records, util = sim.run(tasks, choose)
    l1 = [r for r in records if r[0].level == "L1"]
    n_l1 = len(l1)
    viol_l1 = sum(1 for t, l, s, e in l1 if e - t.arrival > t.deadline) / max(1, n_l1)
    for key in ("alarm", "inspection", "qa"):
        rs = [r for r in records if r[0].type_key == key]
        lats = np.array([e - t.arrival for t, l, s, e in rs])
        viol = sum(1 for t, l, s, e in rs if e - t.arrival > t.deadline) / max(1, len(rs))
        rows.append({
            "seed": seed,
            "type": key,
            "n": len(rs),
            "share_of_l1": len(rs) / max(1, n_l1) if key != "qa" else 0.0,
            "viol": viol,
            "p95": float(np.percentile(lats, 95)),
            "mean_lat": float(lats.mean()),
            "viol_l1_overall": viol_l1,
        })
    print(seed, "L1", round(viol_l1, 4), "alarm/insp/qa",
          [round(next(r["viol"] for r in rows if r["seed"] == seed and r["type"] == k), 3)
           for k in ("alarm", "inspection", "qa")], flush=True)

with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("saved", OUT)
