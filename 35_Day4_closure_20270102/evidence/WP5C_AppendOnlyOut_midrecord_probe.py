# -*- coding: utf-8 -*-
"""DEF-PERF-01 独立负向探测：中间历史记录篡改（不改受控源码）。

用法：python WP5C_AppendOnlyOut_midrecord_probe.py --sim-dir <目标 sim/> --out-dir <输出目录>
记录 AppendOnlyOut._verify_integrity() 对“长度不变、尾记录不变、中间记录被替换”
四类探针的真实行为，以及该篡改是否进入 runner 快照摘要。
"""
import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    sim_dir = Path(args.sim_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(sim_dir))
    sys.path.insert(0, str(sim_dir / "tests"))

    from env import AppendOnlyOut, _Pool
    from load_state_model import RunStateModel
    from scenario_runner_v103f import runner_physical_state_snapshot
    from test_day4_p0 import _task

    def make_task(tid):
        return _task(tid, arrival=float(tid) * 2, local=True, cloud=True, type_key="qa")

    def fresh_out():
        out = AppendOnlyOut()
        for i in range(3):
            out.append((make_task(i), "edge1", float(i), float(i) + 1.0))
        return out

    results = {"generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
               "target_sim_dir": str(sim_dir), "probes": {}}

    def probe(name, mutate):
        out = fresh_out()
        pool = _Pool(1, "edge1")
        pool.out = out
        baseline_digest = out.out_digest()
        baseline_count = out.out_count
        baseline_busy = pool.busy_time()
        mutate(out)
        res = {"baseline_digest": baseline_digest, "baseline_count": baseline_count,
               "baseline_busy_time": baseline_busy,
               "digest_after": None, "digest_error": None,
               "count_after": None, "count_error": None,
               "iter_error": None, "getitem_error": None,
               "busy_time_after": None, "busy_time_error": None}
        try:
            res["digest_after"] = out.out_digest()
        except Exception as exc:
            res["digest_error"] = f"{type(exc).__name__}: {exc}"
        try:
            res["count_after"] = out.out_count
        except Exception as exc:
            res["count_error"] = f"{type(exc).__name__}: {exc}"
        try:
            list(out)
        except Exception as exc:
            res["iter_error"] = f"{type(exc).__name__}: {exc}"
        try:
            out[0]
        except Exception as exc:
            res["getitem_error"] = f"{type(exc).__name__}: {exc}"
        try:
            res["busy_time_after"] = pool.busy_time()
        except Exception as exc:
            res["busy_time_error"] = f"{type(exc).__name__}: {exc}"
        res["digest_changed_or_blocked"] = (
            res["digest_error"] is not None or res["digest_after"] != baseline_digest)
        res["blocked_on_any_access"] = any(
            res[k] is not None for k in ("digest_error", "count_error", "iter_error",
                                         "getitem_error", "busy_time_error"))
        results["probes"][name] = res

    probe("middle_records_replace", lambda o: object.__setattr__(
        o, "_AppendOnlyOut__records", [o._AppendOnlyOut__records[0],
                                      (make_task(99), "edge2", 0.5, 1.5),
                                      o._AppendOnlyOut__records[2]]))
    probe("middle_records_index_assign", lambda o: o._AppendOnlyOut__records.__setitem__(
        1, (make_task(99), "edge2", 0.5, 1.5)))
    probe("middle_rows_index_assign", lambda o: o._AppendOnlyOut__rows.__setitem__(
        1, (999, "edge2", 0.5, 1.5)))
    probe("middle_rows_replace", lambda o: object.__setattr__(
        o, "_AppendOnlyOut__rows", [o._AppendOnlyOut__rows[0],
                                   (999, "edge2", 0.5, 1.5),
                                   o._AppendOnlyOut__rows[2]]))
    probe("tail_records_replace", lambda o: o._AppendOnlyOut__records.__setitem__(
        2, (make_task(88), "edge1", 2.0, 3.0)))

    # 快照层面：中间 _rows 篡改后，out_sha256 是否与基线一致（即是否漏报）
    out = fresh_out()
    sm = RunStateModel(seed=1)
    pools = [_Pool(1, "edge1"), _Pool(2, "edge2"), _Pool(4, "cloud")]
    pools[0].out = out
    tasks = [make_task(i) for i in range(3)]
    snap_base = runner_physical_state_snapshot(pools, tasks, 0.0, 0, state_model=sm,
                                              scenario="E4", task=tasks[0])
    out._AppendOnlyOut__rows[1] = (999, "edge2", 0.5, 1.5)
    try:
        snap_after = runner_physical_state_snapshot(pools, tasks, 0.0, 0, state_model=sm,
                                                    scenario="E4", task=tasks[0])
        results["snapshot_probe"] = {
            "blocked": False,
            "out_sha256_base": snap_base["pools"]["edge1"]["out_sha256"],
            "out_sha256_after": snap_after["pools"]["edge1"]["out_sha256"],
            "equal": snap_base["pools"]["edge1"]["out_sha256"] == snap_after["pools"]["edge1"]["out_sha256"],
        }
    except Exception as exc:
        results["snapshot_probe"] = {"blocked": True, "error": f"{type(exc).__name__}: {exc}"}

    # 可达性只读检查：GuardedPool 是否暴露 out
    pc = (sim_dir / "policy_context.py").read_text(encoding="utf-8")
    results["reachability_static_check"] = {
        "policy_context_mentions_out": "out" in pc,
        "policy_context_exposes_pool_out_attr": "self.out" in pc or ".out =" in pc,
    }
    results["env_source_sha256"] = hashlib.sha256((sim_dir / "env.py").read_bytes()).hexdigest()

    (out_dir / "WP5C_AppendOnlyOut_midrecord_probe.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["DEF-PERF-01 AppendOnlyOut mid-record negative probe",
             f"target_sim_dir={sim_dir}", f"env_sha256={results['env_source_sha256']}"]
    for k, v in results["probes"].items():
        lines.append(f"{k}: digest_changed_or_blocked={v['digest_changed_or_blocked']} "
                     f"blocked_on_any_access={v['blocked_on_any_access']} "
                     f"digest_error={v['digest_error']} busy_time={v['busy_time_after']}")
    lines.append("snapshot_probe=" + json.dumps(results["snapshot_probe"], ensure_ascii=False))
    lines.append("reachability=" + json.dumps(results["reachability_static_check"], ensure_ascii=False))
    (out_dir / "WP5C_AppendOnlyOut_midrecord_probe.log").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
