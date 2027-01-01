# -*- coding: utf-8 -*-
"""DQN 基线训练（2026-12-05，算法选择消融 → 第 4/5 章）。

与 MaskablePPO 同环境（18 维、4 动作）；DQN 不支持动作掩码，
非法本地动作由 env.step 的安全兜底映射到 edge1；评估时用 Q 值掩码。
用法：python train_dqn.py --steps 200000 --load 2.5 --burst 3.0 --tag v10 --train-seed 42
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

import config as C
from gym_env import EdgeOffloadEnv
from obs_view import OBS_VERSION
from gym_env_v103f import EdgeOffloadEnvV103F, SCENARIOS


class DQNExecutedAction(DQN):
    """DQN 不支持动作掩码；env 把非法本地动作兜底为 edge1，replay 必须存实际动作。"""

    def _store_transition(self, replay_buffer, buffer_action, new_obs, reward, dones, infos):
        if any("executed_action" not in info for info in infos):
            raise RuntimeError("DQN replay: info 缺少 executed_action，拒绝静默回退")
        executed = np.asarray(
            [int(info["executed_action"]) for info in infos],
            dtype=np.asarray(buffer_action).dtype,
        ).reshape(np.asarray(buffer_action).shape)
        super()._store_transition(replay_buffer, executed, new_obs, reward, dones, infos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--load", type=float, default=2.5)
    ap.add_argument("--burst", type=float, default=3.0)
    ap.add_argument("--tag", default="v11D_dqn")
    ap.add_argument("--train-seed", type=int, default=42)
    ap.add_argument("--delay-s", type=float, default=0.0)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--obs-version", choices=["18b", "26d-v10.3F"], default="26d-v10.3F")
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="E4")
    args = ap.parse_args()
    if args.obs_version == "18b":
        from obs_view import OBS_VERSION as _OBS_VER
        _OBS_HASH = None
    else:
        from obs_v103f import OBS_VERSION_V103F as _OBS_VER, OBS_SCHEMA_HASH as _OBS_HASH

    run_id = time.strftime("%Y%m%d_%H%M") + f"_dqn_{args.tag}"
    out_dir = os.path.join("..", "results", run_id)
    os.makedirs(out_dir, exist_ok=True)

    def make_env():
        if args.obs_version == "18b":
            env = EdgeOffloadEnv(seed=args.train_seed, load_mult=args.load,
                                 burst_mult=args.burst, delay_s=args.delay_s,
                                 noise=args.noise)
        else:
            env = EdgeOffloadEnvV103F(seed=args.train_seed, load_mult=args.load,
                                      burst_mult=args.burst, delay_s=args.delay_s,
                                      noise=args.noise, scenario=args.scenario)
        return Monitor(env)

    env = DummyVecEnv([make_env])
    model = DQNExecutedAction(
        "MlpPolicy", env, learning_rate=1e-4, buffer_size=200_000,
        learning_starts=5_000, batch_size=256, gamma=0.95,
        train_freq=4, gradient_steps=1, target_update_interval=1_000,
        exploration_fraction=0.3, exploration_final_eps=0.05,
        policy_kwargs=dict(net_arch=[128, 128]), seed=args.train_seed, verbose=0,
    )
    t0 = time.time()
    model.learn(total_timesteps=args.steps)
    duration = time.time() - t0

    path = os.path.join("models", f"dqn_{args.tag}.zip")
    model.obs_meta = {"obs_version": _OBS_VER, "obs_schema_hash": _OBS_HASH,
                      "scenario": args.scenario if args.obs_version != "18b" else None}
    model.save(path)
    meta = {
        "run_id": run_id, "tag": args.tag, "model": "DQN", "steps": args.steps,
        "load_mult": args.load, "burst_mult": args.burst, "duration_s": round(duration, 1),
        "train_seed": args.train_seed, "delay_s": args.delay_s, "noise": args.noise,
        "obs_version": _OBS_VER, "obs_schema_hash": _OBS_HASH,
        "scenario": args.scenario if args.obs_version != "18b" else None,
        "obs_meta": getattr(model, "obs_meta", None),
        "reward_version": f"{os.environ.get('LEVEL_REWARD_MODE', 'penalty')}_L1x{C.LEVELS['L1']['weight']}",
        "seed_manifest": {"train_seed": args.train_seed, "env_seed": args.train_seed},
        "core_sha256": C.core_sha256(), "code_sha256": C.code_sha256(),
        "model_path": os.path.abspath(path), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(), "platform": platform.platform(),
        "command": " ".join(sys.argv),
        **C.formal_meta(),
    }
    json.dump(meta, open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"saved {path} duration={duration:.0f}s")


if __name__ == "__main__":
    main()
