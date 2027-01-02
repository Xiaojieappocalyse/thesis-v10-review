# -*- coding: utf-8 -*-
"""Day4 独立验收：collect_events=True/False 性能与快照膨胀测量（不修改受控源码）。"""
import gc
import json
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "sim"))

from generator import generate
from load_state_model import RunStateModel
from policies_v103f import make_policies_v103f
from scenario_runner_v103f import (runner_physical_state_snapshot,
                                   run_policy_v103f, tasks_physical_hash)

SCALES = (10, 50, 100, 200, 500, 1000)
BASE_TASKS = None


def base_tasks():
    global BASE_TASKS
    if BASE_TASKS is None:
        sm = RunStateModel(seed=1)
        raw = generate(1000, load_mult=1.0, scenario="E4", state_model=sm)
        BASE_TASKS = sorted(raw, key=lambda x: (x.arrival, x.tid))
    return BASE_TASKS


def measure_one(tasks, policy, sm, collect):
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    out, util, events = run_policy_v103f(
        tasks, policy, scenario="E4", state_model=sm, policy_name="Greedy",
        collect_events=collect, seed=1)
    elapsed = time.perf_counter() - t0
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rec = {"collect_events": collect, "elapsed_s": round(elapsed, 4),
           "peak_mem_mb": round(peak / (1024 * 1024), 3),
           "events": len(events), "out_records": len(out)}
    if collect and events:
        sizes = [len(json.dumps(ev["pre_state_snapshot"], ensure_ascii=False,
                                separators=(",", ":")).encode("utf-8"))
                 for ev in events]
        out_sizes = [len(json.dumps({k: v["out"] for k, v in
                                     ev["pre_state_snapshot"]["pools"].items()},
                                    ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
                     for ev in events]
        rec.update({
            "single_event_snapshot_bytes_mean": round(sum(sizes) / len(sizes), 1),
            "single_event_snapshot_bytes_max": max(sizes),
            "pools_out_bytes_mean": round(sum(out_sizes) / len(out_sizes), 1),
            "pools_out_bytes_max": max(out_sizes),
            "pools_out_share_pct": round(100.0 * sum(out_sizes) / sum(sizes), 2),
            "all_events_snapshot_total_mb": round(sum(sizes) / (1024 * 1024), 3),
        })
    return rec


def main():
    results = {}
    base = base_tasks()
    for n in SCALES:
        tasks = base[:n]
        sm = RunStateModel(seed=1)
        policy = make_policies_v103f(seed=1, scenario="E4", state_model=sm)["greedy_ept"]
        r_false = measure_one(tasks, policy, sm, False)
        r_true = measure_one(tasks, policy, sm, True)
        results[str(n)] = {"false": r_false, "true": r_true}
        print(f"N={n:4d} | False {r_false['elapsed_s']:7.3f}s {r_false['peak_mem_mb']:8.2f}MB | "
              f"True {r_true['elapsed_s']:7.3f}s {r_true['peak_mem_mb']:8.2f}MB | "
              f"snap_mean={r_true.get('single_event_snapshot_bytes_mean', 0):9.1f}B "
              f"out_share={r_true.get('pools_out_share_pct', 0):5.2f}% "
              f"events_total={r_true.get('all_events_snapshot_total_mb', 0):7.3f}MB", flush=True)

    # 量化每次快照中动态 tasks_physical_hash 的开销（N=1000）
    tasks = base[:1000]
    sm = RunStateModel(seed=1)
    policy = make_policies_v103f(seed=1, scenario="E4", state_model=sm)["greedy_ept"]
    from env import _Pool
    pools = [_Pool(1, "edge1"), _Pool(2, "edge2"), _Pool(4, "cloud")]
    reps = 300
    t0 = time.perf_counter()
    for _ in range(reps):
        tasks_physical_hash(tasks)
    per_hash_ms = (time.perf_counter() - t0) / reps * 1000
    t0 = time.perf_counter()
    for _ in range(reps):
        runner_physical_state_snapshot(pools, tasks, 0.0, 0, state_model=sm,
                                       scenario="E4", task=tasks[0])
    per_snap_ms = (time.perf_counter() - t0) / reps * 1000
    results["component_cost_N1000"] = {
        "reps": reps,
        "tasks_physical_hash_ms_per_call": round(per_hash_ms, 4),
        "full_runner_snapshot_ms_per_call": round(per_snap_ms, 4),
        "hash_share_of_snapshot_pct": round(100.0 * per_hash_ms / per_snap_ms, 2),
    }
    (ROOT / "perf_measure_result.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("component:", results["component_cost_N1000"])


if __name__ == "__main__":
    main()
