# -*- coding: utf-8 -*-
"""WP5-C1 独立复验步骤 1：固定提交与隔离源码绑定核验。"""
import argparse, datetime, hashlib, json, re, subprocess
from pathlib import Path


def run(cmd, cwd):
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--sim-dir", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--impl-commit", required=True)
    ap.add_argument("--baseline-parent", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    repo = Path(args.repo).resolve()
    sim = Path(args.sim_dir).resolve()
    out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    commit = args.commit
    checks = {}
    head = run(["git", "rev-parse", "HEAD"], repo).stdout.strip()
    checks["head_equals_target"] = (head == commit)
    checks["head_commit"] = head
    checks["working_tree_clean"] = (run(["git", "status", "--porcelain"], repo).stdout.strip() == "")
    checks["working_tree_status"] = run(["git", "status", "--porcelain"], repo).stdout.strip()
    # implementation commit diff scope
    impl_files = [x for x in run(["git", "-c", "core.quotepath=false", "diff", "--name-only", f"{args.impl_commit}^", args.impl_commit], repo).stdout.splitlines() if x]
    expected_impl = sorted([
        "v10.3F_implementation_20270102/sim/env.py",
        "v10.3F_implementation_20270102/sim/tests/test_day4b_append_only_integrity.py",
        "v10.3F_implementation_20270102/sim/tests/test_day4b_perf_ledger.py",
        "v10.3F_implementation_20270102/SOURCE_MANIFEST_sha256.txt",
    ])
    checks["impl_commit"] = args.impl_commit
    checks["impl_parent_equals_design_baseline"] = (
        run(["git", "rev-parse", f"{args.impl_commit}^"], repo).stdout.strip() == args.baseline_parent)
    checks["impl_changed_files"] = sorted(impl_files)
    checks["impl_scope_exact"] = (sorted(impl_files) == expected_impl)
    # evidence commit scope
    ev_files = [x for x in run(["git", "-c", "core.quotepath=false", "diff", "--name-only", f"{args.impl_commit}", commit], repo).stdout.splitlines() if x]
    checks["evidence_changed_files"] = sorted(ev_files)
    checks["evidence_scope_only_38_dir"] = all(x.startswith("38_WP5C1_implementation_20270102/") for x in ev_files)
    checks["controlled_dir_unchanged_after_impl"] = (
        run(["git", "diff", "--name-only", args.impl_commit, commit, "--", "v10.3F_implementation_20270102"], repo).stdout.strip() == "")
    # manifest 99 entries vs isolated working tree and commit blobs
    man_path = repo / "v10.3F_implementation_20270102/SOURCE_MANIFEST_sha256.txt"
    lines = man_path.read_text(encoding="utf-8").splitlines()
    mismatches = []
    checked = 0
    for line in lines:
        m = re.match(r"^([0-9a-f]{64})  (.+)  \((\d+) bytes\)$", line)
        if not m:
            mismatches.append({"line": line, "reason": "format"})
            continue
        h, rel, size = m.group(1), m.group(2), int(m.group(3))
        f = repo / rel
        if not f.is_file():
            mismatches.append({"path": rel, "reason": "missing"}); continue
        b = f.read_bytes()
        blob = run(["git", "show", f"{commit}:{rel}"], repo).stdout.encode() if False else subprocess.run(
            ["git", "show", f"{commit}:{rel}"], cwd=str(repo), capture_output=True).stdout
        if sha(b) != h or len(b) != size or b != blob:
            mismatches.append({"path": rel, "manifest": [h, size], "actual": [sha(b), len(b)], "blob_eq": b == blob})
        checked += 1
    checks["manifest_entry_count"] = len(lines)
    checks["manifest_entries_checked"] = checked
    checks["manifest_mismatches"] = mismatches
    checks["manifest_all_match_isolated_tree_and_blob"] = (len(lines) == 99 and not mismatches)
    # all sim files equal commit blobs
    sim_rel_prefix = "v10.3F_implementation_20270102/sim/"
    tracked = subprocess.run(["git", "ls-tree", "-r", "--name-only", commit, "--", "v10.3F_implementation_20270102/sim"],
                             cwd=str(repo), capture_output=True, text=True, check=True).stdout.splitlines()
    sim_bad = []
    for rel in tracked:
        f = repo / rel
        blob = subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=str(repo), capture_output=True).stdout
        if not f.is_file() or f.read_bytes() != blob:
            sim_bad.append(rel)
    checks["sim_tracked_files"] = len(tracked)
    checks["sim_files_not_byte_identical_to_commit"] = sim_bad
    checks["sim_isolated_equals_commit_tree"] = not sim_bad
    checks["sim_dir_arg"] = str(sim)
    checks["isolated_repo_path"] = str(repo)
    checks["all_pass"] = all([
        checks["head_equals_target"], checks["working_tree_clean"],
        checks["impl_parent_equals_design_baseline"], checks["impl_scope_exact"],
        checks["evidence_scope_only_38_dir"], checks["controlled_dir_unchanged_after_impl"],
        checks["manifest_all_match_isolated_tree_and_blob"], checks["sim_isolated_equals_commit_tree"],
    ])
    result = {"generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
              "step": "1_source_binding", "checks": checks}
    (out/"source_binding_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    lines_out = [
        "WP5-C1 independent reverification step 1: source binding",
        f"target_commit={commit} isolated_head={head} clean={checks['working_tree_clean']}",
        f"impl_commit={args.impl_commit} impl_scope_exact={checks['impl_scope_exact']} files={checks['impl_changed_files']}",
        f"evidence_files={len(ev_files)} only_38_dir={checks['evidence_scope_only_38_dir']} controlled_unchanged={checks['controlled_dir_unchanged_after_impl']}",
        f"manifest_entries={len(lines)} checked={checked} mismatches={len(mismatches)}",
        f"sim_tracked_files={len(tracked)} not_identical={len(sim_bad)}",
        f"all_pass={checks['all_pass']}",
    ]
    (out/"source_binding.log").write_text("\n".join(lines_out)+"\n", encoding="utf-8")
    print("\n".join(lines_out))


if __name__ == "__main__":
    main()
