# -*- coding: utf-8 -*-
"""G1–G3：用 V10_COMPAT=1 重算 v10 金标准，逐项比对 tests/golden_v10.json。"""
import json
import os
import sys

os.environ["V10_COMPAT"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gen_v10_hashes import task_hash, policy_hash, gym_hash

GOLD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden_v10.json")


def main():
    gold = json.load(open(GOLD, encoding="utf-8"))
    bad = []
    for seed in (1, 2, 3):
        for load in (1.0, 2.5, 5.0):
            k = f"{seed}_{load}"
            if task_hash(seed, load) != gold["tasks"][k]:
                bad.append(f"tasks {k}")
    for seed in (1, 2):
        for load in (2.5, 3.0):
            k = f"{seed}_{load}"
            if policy_hash(seed, load) != gold["policies"][k]:
                bad.append(f"policies {k}")
    gh, n = gym_hash()
    if gh != gold["gym"]["hash"] or n != gold["gym"]["steps"]:
        bad.append("gym")
    if bad:
        print("FAIL:", bad)
        return 1
    print("PASS: G1/G2/G3 v10 goldens unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
