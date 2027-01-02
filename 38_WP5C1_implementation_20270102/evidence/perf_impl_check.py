# -*- coding: utf-8 -*-
"""WP5-C1 DEF-PERF-01 实施后开发侧性能核查（非独立验收证据）。

对比：
- legacy：aa7fdfe 的 AppendOnlyOut（通过 monkeypatch env.AppendOnlyOut，不修改源码）；
- new：当前受控 env.AppendOnlyOut（WP5-C1 实现）。

覆盖：
1) 真实 _Pool.busy_time()（N=1000 记录）；
2) 快照热路径 (out_count, out_digest) 单池调用；
3) run_policy_v103f False/True 完整模拟耗时与 tracemalloc 峰值内存（N 可配置）。
"""
import argparse
import gc
import hashlib
import json
import sys
import time
import tracemalloc
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scales", nargs="+", type=int, default=[100, 300])
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--no-tracemalloc", action="store_true")
    args = ap.parse_args()
    sim_dir = Path(args.sim_dir).resolve()
    sys.path.insert(0, str(sim_dir))
    import env
    from generator import generate
    from load_state_model import RunStateModel
    from policies_v103f import make_policies_v103f
    from scenario_runner_v103f import run_policy_v103f

    NewOut = env.AppendOnlyOut

    class LegacyAppendOnlyOut:
        __slots__ = ("__records", "__rows", "__hasher", "__count", "__last_row")

        def __init__(self):
            object.__setattr__(self, "_LegacyAppendOnlyOut__records", [])
            object.__setattr__(self, "_LegacyAppendOnlyOut__rows", [])
            object.__setattr__(self, "_LegacyAppendOnlyOut__hasher", hashlib.sha256(b"["))
            object.__setattr__(self, "_LegacyAppendOnlyOut__count", 0)
            object.__setattr__(self, "_LegacyAppendOnlyOut__last_row", None)

        def append(self, rec):
            task, layer, start, end = rec
            row = (int(task.tid), str(layer), round(float(start), 9), round(float(end), 9))
            row_bytes = json.dumps(list(row), ensure_ascii=False, sort_keys=True,
                                   separators=(",", ":"), default=str).encode("utf-8")
            hasher = self.__hasher
            if self.__count:
                hasher.update(b",")
            hasher.update(row_bytes)
            self.__records.append((task, str(layer), float(start), float(end)))
            self.__rows.append(row)
            object.__setattr__(self, "_LegacyAppendOnlyOut__last_row", row)
            object.__setattr__(self, "_LegacyAppendOnlyOut__count", self.__count + 1)

        def _verify_integrity(self):
            if len(self.__records) != self.__count or len(self.__rows) != self.__count:
                raise AssertionError("length")
            if self.__count:
                rec = self.__records[-1]
                tail = (int(rec[0].tid), str(rec[1]),
                        round(float(rec[2]), 9), round(float(rec[3]), 9))
                if tail != self.__last_row or self.__rows[-1] != self.__last_row:
                    raise AssertionError("tail")

        @property
        def out_count(self):
            self._verify_integrity()
            return self.__count

        def out_digest(self):
            self._verify_integrity()
            h = self.__hasher.copy()
            h.update(b"]")
            return h.hexdigest()

        def __len__(self):
            return self.__count

        def __iter__(self):
            self._verify_integrity()
            return iter(self.__records)

        def __getitem__(self, idx):
            self._verify_integrity()
            return self.__records[idx]

    class DummyTask:
        __slots__ = ("tid",)

        def __init__(self, tid):
            self.tid = tid

    def clone_models(tasks):
        # 每档/每类重新构造任务与状态模型，避免 state_model/pool 状态残留
        sm = RunStateModel(seed=1)
        raw = generate(1000, load_mult=1.0, scenario="E4", state_model=sm)
        raw = sorted(raw, key=lambda x: (x.arrival, x.tid))
        return raw[:tasks], sm

    results = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": sys.version,
        "sim_dir": str(sim_dir),
        "note": "developer-side implementation check only; not independent acceptance evidence",
    }

    # 1) 真实 _Pool.busy_time（N=1000 记录）
    def make_pool(out_cls, n=1000):
        env.AppendOnlyOut = out_cls
        try:
            pool = env._Pool(1, "edge1")
        finally:
            env.AppendOnlyOut = NewOut
        for i in range(n):
            pool.out.append((DummyTask(i), "edge1", float(i), float(i) + 1.0))
        return pool

    component = {}
    for name, cls in (("legacy", LegacyAppendOnlyOut), ("new", NewOut)):
        pool = make_pool(cls, 1000)
        samples = []
        for _ in range(9):
            t0 = time.perf_counter_ns()
            val = pool.busy_time()
            t1 = time.perf_counter_ns()
            samples.append((t1 - t0) / 1000.0)
        samples.sort()
        # 快照对热路径
        pair_samples = []
        for _ in range(9):
            t0 = time.perf_counter_ns()
            for _ in range(1000):
                _ = (pool.out.out_count, pool.out.out_digest())
            t1 = time.perf_counter_ns()
            pair_samples.append((t1 - t0) / 1000.0 / 1000.0)
        pair_samples.sort()
        component[name] = {
            "busy_time_n1000_us_median": round(sorted(samples)[len(samples) // 2], 2),
            "busy_time_samples_us": [round(x, 2) for x in samples],
            "snapshot_pair_us_median": round(sorted(pair_samples)[len(pair_samples) // 2], 4),
            "snapshot_pair_samples_us": [round(x, 4) for x in pair_samples],
        }
    results["component"] = component

    # 2) 端到端 run_policy_v103f（False/True；旧/新各一次）
    for n in args.scales:
        scale_res = {}
        order = [("new", NewOut), ("legacy", LegacyAppendOnlyOut)] if args.reverse else [("legacy", LegacyAppendOnlyOut), ("new", NewOut)]
        for mode, cls in order:
            for collect in (False, True):
                env.AppendOnlyOut = cls
                tasks, sm = clone_models(n)
                policy = make_policies_v103f(seed=1, scenario="E4", state_model=sm)["greedy_ept"]
                gc.collect()
                if not args.no_tracemalloc:
                    tracemalloc.start()
                t0 = time.perf_counter()
                try:
                    out, util, events = run_policy_v103f(
                        tasks, policy, scenario="E4", state_model=sm,
                        policy_name="Greedy", collect_events=collect, seed=1)
                finally:
                    elapsed = time.perf_counter() - t0
                    if not args.no_tracemalloc:
                        _cur, peak = tracemalloc.get_traced_memory()
                        tracemalloc.stop()
                    else:
                        peak = 0
                    env.AppendOnlyOut = NewOut
                rec = {
                    "elapsed_s": round(elapsed, 4),
                    "peak_mem_mb": round(peak / (1024 * 1024), 3),
                    "events": len(events),
                    "out_records": len(out),
                    "util_keys": sorted(util),
                }
                scale_res[f"{mode}_{'true' if collect else 'false'}"] = rec
                print(f"N={n} {mode:6s} {'True' if collect else 'False':5s} "
                      f"{rec['elapsed_s']:8.3f}s {rec['peak_mem_mb']:8.2f}MB events={rec['events']}",
                      flush=True)
        results[str(n)] = scale_res

    out_path = Path(args.out)
    out_path.write_bytes(json.dumps(results, ensure_ascii=False, indent=2).encode("utf-8") + b"\n")
    print("SAVED", out_path)


if __name__ == "__main__":
    main()
