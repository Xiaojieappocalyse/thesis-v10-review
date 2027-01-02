# -*- coding: utf-8 -*-
"""v10.3-F 实验配置与模型版本绑定 manifest（P0-6）。

即使代码、模型、schema 各自合法，也必须证明它们组合成已登记的实验配置。
"""
import hashlib
import json
import os
import subprocess

from obs_v103f import OBS_SCHEMA_HASH, OBS_SCHEMA_PATH

POLICY_VERSION = "v10.3F-policies-rev0"
REWARD_VERSION = "v10.3F-reward-rev0"
RNG_VERSION = "keyed-sha256-v1"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit():
    try:
        p = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                           text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
        if p.returncode == 0:
            return p.stdout.strip()
    except Exception:
        pass
    return "UNKNOWN"


def scenario_config_hash(scenario, load_mult, burst_mult, seeds, extra=None):
    payload = {
        "scenario": scenario,
        "load_mult": float(load_mult),
        "burst_mult": float(burst_mult),
        "seeds": [int(s) for s in seeds],
        "extra": extra or {},
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_experiment_manifest(scenario, seeds, load_mult=1.0, burst_mult=1.0,
                              checkpoint_path=None, seed_manifest=None,
                              policy_version=POLICY_VERSION,
                              reward_version=REWARD_VERSION,
                              rng_version=RNG_VERSION,
                              obs_schema_hash=None):
    if seed_manifest is None:
        seed_manifest = {"eval": [int(s) for s in seeds],
                         "train": [42, 43, 44, 45, 46],
                         "pilot": list(range(31, 41)),
                         "retest": list(range(51, 61))}
    return {
        "code_commit": git_commit(),
        "obs_schema_hash": obs_schema_hash or OBS_SCHEMA_HASH,
        "obs_schema_path": os.path.basename(OBS_SCHEMA_PATH),
        "checkpoint_hash": sha256_file(checkpoint_path) if checkpoint_path else None,
        "scenario_config_hash": scenario_config_hash(scenario, load_mult, burst_mult, seeds),
        "seed_manifest": seed_manifest,
        "policy_version": policy_version,
        "reward_version": reward_version,
        "rng_version": rng_version,
    }


def manifest_hash(manifest):
    raw = json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_manifest(manifest, checkpoint_path=None, obs_schema_hash=None):
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be dict")
    required = ("code_commit", "obs_schema_hash", "scenario_config_hash",
                "seed_manifest", "policy_version", "reward_version", "rng_version")
    missing = [k for k in required if k not in manifest]
    if missing:
        raise ValueError(f"manifest missing fields: {missing}")
    want_schema = obs_schema_hash or OBS_SCHEMA_HASH
    if manifest["obs_schema_hash"] != want_schema:
        raise ValueError("manifest obs_schema_hash mismatch")
    if checkpoint_path is not None:
        if not manifest.get("checkpoint_hash"):
            raise ValueError("manifest missing checkpoint_hash")
        if manifest["checkpoint_hash"] != sha256_file(checkpoint_path):
            raise ValueError("manifest checkpoint_hash mismatch")
    return True
