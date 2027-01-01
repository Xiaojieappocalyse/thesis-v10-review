# -*- coding: utf-8 -*-
"""指标口径唯一来源（2026-11-29 抽库，遵循代码规范第四节）。"""
import numpy as np

from env import energy_use


def summarize(records):
    """records: [(task, layer, start, end)] → 指标 dict。"""
    lat = np.array([e - t.arrival for t, l, s, e in records])
    viol = np.array([1.0 if (e - t.arrival) > t.deadline else 0.0 for t, l, s, e in records])
    lv = np.array([t.level for t, l, s, e in records])
    tp = np.array([t.type_key for t, l, s, e in records])
    tard = np.array([max(0.0, (e - t.arrival) - t.deadline) *
                     (2.0 if t.level == "L1" else 1.0) for t, l, s, e in records])
    energy = np.array([energy_use(t, l, e - s) for t, l, s, e in records])
    out = {}
    for l in ("L1", "L2"):
        m = lv == l
        out[f"viol_{l}"] = float(viol[m].mean()) if m.any() else float("nan")
        out[f"lat_{l}"] = float(lat[m].mean()) if m.any() else float("nan")
    for k in ("alarm", "inspection", "qa"):
        m = tp == k
        out[f"p95_{k}"] = float(np.percentile(lat[m], 95)) if m.any() else float("nan")
    out["tard"] = float(tard.mean())
    out["energy"] = float(energy.mean())
    return out
