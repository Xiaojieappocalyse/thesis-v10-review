# -*- coding: utf-8 -*-
"""生成 v10 金标准哈希（G1–G3）；旧/新代码各跑一次，输出 JSON。"""
import hashlib
import json
import os
import random
import sys

os.environ.setdefault("OUTPUT_LENGTH_MODE", "oracle")
os.environ.setdefault("DEADLINE_RULE", "legacy")
os.environ.setdefault("DEADLINE_MIN_FACTOR", "1.15")
if os.environ.get("NEW_CODE") == "1":
    os.environ["V10_COMPAT"] = "1"

if os.environ.get("USE_CWD") != "1":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from generator import generate
from env import Simulator
from policies import make_policies
from metrics import summarize
from gym_env import EdgeOffloadEnv


def h(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def task_hash(seed, load):
    rows = []
    for t in generate(seed, load_mult=load, burst_mult=3.0):
        rows.append([t.tid, t.type_key, round(t.arrival, 9), t.data_bytes,
                     t.input_tokens, t.output_tokens, round(t.deadline, 9),
                     int(t.local_rule_ok), round(t.tf1, 9), round(t.tf2, 9),
                     round(t.cloud_net, 9), round(t.output_est, 9)])
    return h(rows)


def policy_hash(seed, load):
    out = {}
    pols = make_policies(seed)
    for name in ("static_rule", "all_edge", "nearest_feasible", "edf", "random"):
        tasks = generate(seed, load_mult=load, burst_mult=3.0)
        recs, util = Simulator().run(tasks, pols[name])
        m = summarize(recs)
        m.update(util)
        out[name] = {k: round(float(v), 9) for k, v in m.items()}
    return h(out)


def gym_hash(seed=42, load=2.5, steps=1200):
    env = EdgeOffloadEnv(seed=seed, load_mult=load, burst_mult=3.0)
    env.reset()
    rng = random.Random(123)
    rews = []
    for _ in range(steps):
        _, r, done, trunc, _ = env.step(rng.choice([0, 1, 2, 3]))
        rews.append(round(float(r), 12))
        if done or trunc:
            break
    return h(rews), len(rews)


if __name__ == "__main__":
    res = {"tasks": {}, "policies": {}, "gym": {}}
    for seed in (1, 2, 3):
        for load in (1.0, 2.5, 5.0):
            res["tasks"][f"{seed}_{load}"] = task_hash(seed, load)
    for seed in (1, 2):
        for load in (2.5, 3.0):
            res["policies"][f"{seed}_{load}"] = policy_hash(seed, load)
    gh, n = gym_hash()
    res["gym"] = {"hash": gh, "steps": n}
    print(json.dumps(res, sort_keys=True))
