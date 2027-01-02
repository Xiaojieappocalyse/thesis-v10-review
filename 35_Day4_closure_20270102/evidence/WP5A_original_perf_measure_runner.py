# -*- coding: utf-8 -*-
"""C-05 复现启动包装器：不修改原始 perf_measure.py，重建其假定的目录布局后执行。

原始脚本 WP5A_original_perf_measure.py 使用：
    ROOT = Path(__file__).resolve().parent
    sys.path.insert(0, str(ROOT / "sim"))
因此必须在脚本同级提供 sim/。本包装器把原始脚本字节原样复制到临时运行目录，
并将目标隔离 sim/ 复制到同级的 sim/，再以子进程运行；原始归档文件一字不改。
"""
import argparse
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_SCRIPT = Path(__file__).resolve().parent / "WP5A_original_perf_measure.py"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Reproduce archived perf_measure.py without editing it")
    ap.add_argument("--sim-dir", required=True, help="目标受控 sim/ 隔离目录")
    ap.add_argument("--original-script", default=str(DEFAULT_SCRIPT))
    ap.add_argument("--out-dir", required=True, help="复现输出目录")
    ap.add_argument("--run", action="store_true",
                    help="实际执行性能测量；不传则只做布局与哈希预检")
    args = ap.parse_args()

    sim_dir = Path(args.sim_dir).resolve()
    script = Path(args.original_script).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    script_hash = sha256(script)
    env = {
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "original_script": str(script),
        "original_script_sha256": script_hash,
        "target_sim_dir": str(sim_dir),
        "target_sim_dir_file_count": len([p for p in sim_dir.rglob("*")
                                          if p.is_file() and "__pycache__" not in p.parts]),
        "target_env_sha256": sha256(sim_dir / "env.py") if (sim_dir / "env.py").exists() else None,
        "target_runner_sha256": sha256(sim_dir / "scenario_runner_v103f.py")
                               if (sim_dir / "scenario_runner_v103f.py").exists() else None,
        "layout_requirement": "perf_measure.py 与 sim/ 同级；原始脚本内容保持不变",
        "executed": False,
    }
    if args.run:
        tmp = Path(tempfile.mkdtemp(prefix="wp5a_perf_repro_"))
        try:
            (tmp / "perf_measure.py").write_bytes(script.read_bytes())
            shutil.copytree(sim_dir, tmp / "sim",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            assert sha256(tmp / "perf_measure.py") == script_hash, "script bytes changed"
            proc = subprocess.run([sys.executable, str(tmp / "perf_measure.py")],
                                  cwd=str(tmp), capture_output=True, text=True)
            (out_dir / "WP5A_perf_measure_repro.log").write_text(
                proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else ""),
                encoding="utf-8")
            res = tmp / "perf_measure_result.json"
            if res.exists():
                shutil.copyfile(res, out_dir / "WP5A_perf_measure_repro_result.json")
            env.update({"executed": True, "returncode": proc.returncode,
                        "runtime_dir": str(tmp),
                        "result_copied": res.exists()})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    (out_dir / "WP5A_perf_measure_runner_preflight.json").write_text(
        json.dumps(env, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(env, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
