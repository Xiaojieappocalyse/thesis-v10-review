# -*- coding: utf-8 -*-
"""WP5-C1 设计原型 v2 性能/内存对比（非受控源码，非验收证据）。

对照基线：aa7fdfe 中 AppendOnlyOut 的逐行等价副本（LegacyAppendOnlyOut）。
测量原型相对当前实现的常数开销，确认设计不会让 Day4-PERF 已获得的 A1–A4 改善回退。
输出 evidence/proto_v2_bench.json。
"""
import hashlib
import json
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from append_only_out_proto_v2 import AppendOnlyOut as ProtoOut


# ---- 对照：aa7fdfe / ebd9dec 当前 AppendOnlyOut 的忠实副本（仅用于基准，不改动源码） ----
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


class Task:
    __slots__ = ("tid",)

    def __init__(self, tid):
        self.tid = tid


def build(cls, n, tasks):
    out = cls()
    for i in range(n):
        out.append((tasks[i], "edge1", i * 0.5, i * 0.5 + 0.75))
    return out


def time_calls(fn, repeats, number):
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        for _ in range(number):
            fn()
        t1 = time.perf_counter_ns()
        samples.append((t1 - t0) / number / 1000.0)  # microseconds per call
    samples.sort()
    return {"median_us": round(statistics.median(samples), 4),
            "min_us": round(samples[0], 4),
            "max_us": round(samples[-1], 4),
            "samples_us": [round(x, 4) for x in samples]}


def main():
    n_build = 5000
    tasks = [Task(i) for i in range(n_build)]
    results = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": sys.version,
        "platform": platform.platform(),
        "note": "design feasibility only (v2 prototype); not acceptance evidence",
    }

    # 摘要等价性
    legacy = build(LegacyAppendOnlyOut, 37, tasks)
    proto = build(ProtoOut, 37, tasks)
    results["digest_equivalence"] = {
        "equal": legacy.out_digest() == proto.out_digest(),
        "digest": proto.out_digest(),
        "proto_verify_full": proto.verify_full(),
    }

    # 构建 5000 条：耗时与峰值内存
    build_stats = {}
    for name, cls in (("legacy", LegacyAppendOnlyOut), ("proto", ProtoOut)):
        best_time = None
        peak_mem = None
        for _ in range(3):
            tracemalloc.start()
            t0 = time.perf_counter_ns()
            out = build(cls, n_build, tasks)
            t1 = time.perf_counter_ns()
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            elapsed = (t1 - t0) / 1e9
            if best_time is None or elapsed < best_time:
                best_time = elapsed
            if peak_mem is None or peak < peak_mem:
                peak_mem = peak
        build_stats[name] = {
            "append_n": n_build,
            "elapsed_s_min_of_3": round(best_time, 4),
            "peak_traced_bytes": peak_mem,
            "peak_bytes_per_record": round(peak_mem / n_build, 1),
            "digest": out.out_digest(),
        }
    results["build"] = build_stats

    # 热路径读取（N=1000 records 已建立）
    n_records = 1000
    legacy = build(LegacyAppendOnlyOut, n_records, tasks)
    proto = build(ProtoOut, n_records, tasks)
    hot = {}
    for name, obj in (("legacy", legacy), ("proto", proto)):
        hot[name] = {
            "out_count": time_calls(lambda o=obj: o.out_count, repeats=5, number=5000),
            "out_digest": time_calls(lambda o=obj: o.out_digest(), repeats=5, number=5000),
            "snapshot_pair": time_calls(lambda o=obj: (o.out_count, o.out_digest()),
                                        repeats=5, number=5000),
            "busy_time_iter": time_calls(
                lambda o=obj: sum(e - s for _, _l, s, e in o),
                repeats=5, number=200),
        }
    hot["proto"]["verify_full"] = time_calls(lambda: proto.verify_full(),
                                              repeats=3, number=30)
    results["hot_path_N1000"] = hot

    # 快照对（out_count+out_digest）相对开销
    l_pair = hot["legacy"]["snapshot_pair"]["median_us"]
    p_pair = hot["proto"]["snapshot_pair"]["median_us"]
    results["snapshot_pair_ratio_proto_over_legacy"] = round(p_pair / l_pair, 3)
    results["snapshot_pair_added_us_per_pool_event"] = round(p_pair - l_pair, 4)
    # 3 池 × 3 阶段 × N=1000 事件的最坏附加耗时上界估算（不含动态插入开销）
    results["estimated_added_s_N1000_3pools_3phase"] = round(
        (p_pair - l_pair) * 9 * 1000 / 1e6, 4)

    out_path = HERE.parent.parent / "evidence" / "proto_v2_bench.json"
    out_path.write_bytes(json.dumps(results, ensure_ascii=False, indent=2).encode("utf-8") + b"\n")
    print("WP5-C1 prototype_v2 benchmark (design feasibility only; not acceptance evidence)")
    print(f"python={sys.version.split()[0]} platform={platform.platform()}")
    print(f"digest_equivalence={results['digest_equivalence']['equal']} "
          f"proto_verify_full={results['digest_equivalence']['proto_verify_full']}")
    for name in ("legacy", "proto"):
        b = results["build"][name]
        print(f"build[{name}]: n={b['append_n']} elapsed_s_min={b['elapsed_s_min_of_3']} "
              f"peak_bytes_per_record={b['peak_bytes_per_record']} digest={b['digest'][:16]}...")
    for name in ("legacy", "proto"):
        h = results["hot_path_N1000"][name]
        print(f"hot[{name}]: out_count_us={h['out_count']['median_us']} "
              f"out_digest_us={h['out_digest']['median_us']} "
              f"snapshot_pair_us={h['snapshot_pair']['median_us']} "
              f"busy_time_us={h['busy_time_iter']['median_us']}"
              + (f" verify_full_us={h['verify_full']['median_us']}" if "verify_full" in h else ""))
    print(f"snapshot_pair_ratio={results['snapshot_pair_ratio_proto_over_legacy']} "
          f"added_us_per_pool_event={results['snapshot_pair_added_us_per_pool_event']} "
          f"estimated_added_s_N1000_3pools_3phase={results['estimated_added_s_N1000_3pools_3phase']}")
    print(f"full_json=evidence/proto_v2_bench.json")


if __name__ == "__main__":
    main()
