# -*- coding: utf-8 -*-
"""MaskablePPO 训练入口（→ 第 4 章算法设计）。

特性（对应《代码规范与结构约定 v2》）：
- 检查点：每 --save-freq 步保存到 models/checkpoints/（on-policy，断点=权重）
- 最优模型：MaskableEvalCallback 按固定种子评估保存 models/best/
- 断点续训：--resume <zip> | latest
- 日志：logs/train_ppo.log + results/<run_id>/train.log 双写
- 元数据：results/<run_id>/metadata.json（参数/版本/时间）

故障排查顺序：train.log → train_curve.png → checkpoints/<step>_steps.zip
"""
import argparse
import glob
import json
import os
import platform
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.wrappers import ActionMasker

import config as C
from generator import _apply_deadline_rule
from gym_env import EdgeOffloadEnv
from log_utils import setup_logging
from obs_view import OBS_VERSION

SIM_DIR = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(SIM_DIR)


def mask_fn(env):
    return env.unwrapped.action_masks()


class RewardTracker(BaseCallback):
    """收集回合回报，按 log_every 记日志与 CSV 数据。"""

    def __init__(self, logger, log_every=5000):
        super().__init__()
        self.log = logger
        self.log_every = log_every
        self.ep_rews = []
        self.rows = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.ep_rews.append(info["episode"]["r"])
        if self.n_calls % self.log_every == 0:
            mean = float(np.mean(self.ep_rews[-20:])) if self.ep_rews else float("nan")
            self.rows.append((self.n_calls, mean))
            self.log.info("steps=%d ep_rew_mean=%.2f", self.n_calls, mean)
        return True


def find_latest_checkpoint(ckpt_dir: str) -> str:
    files = glob.glob(os.path.join(ckpt_dir, "*_steps.zip"))
    if not files:
        raise SystemExit("未找到检查点，请先训练或显式指定 --resume 路径")
    return max(files, key=os.path.getmtime)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--load", type=float, default=2.5)
    ap.add_argument("--burst", type=float, default=3.0)
    ap.add_argument("--tag", default="v0")
    ap.add_argument("--save-freq", type=int, default=20_000)
    ap.add_argument("--eval-freq", type=int, default=10_000)
    ap.add_argument("--resume", default=None, help="检查点/模型路径，或 'latest'")
    ap.add_argument("--mask-tf", action="store_true", help="对照臂：tf 维置常数（归因实验）")
    ap.add_argument("--train-seed", type=int, default=42, help="训练种子（评估种子为其 +1）")
    ap.add_argument("--delay-s", type=float, default=0.0, help="负载观测延迟（秒，A1.1）")
    ap.add_argument("--noise", type=float, default=0.0, help="负载观测相对噪声（A1.1）")
    args = ap.parse_args()

    run_id = time.strftime("%Y%m%d_%H%M") + f"_ppo_{args.tag}"
    out_dir = os.path.join(BASE, "results", run_id)
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    best_dir = os.path.join(out_dir, "best")
    os.makedirs(out_dir, exist_ok=True)
    logger = setup_logging("train_ppo", os.path.join(BASE, "logs"))
    file_logger = setup_logging(f"train_{run_id}", out_dir)
    logger.info("run_id=%s load=%.1f burst=%.1f steps=%d save_freq=%d eval_freq=%d",
                run_id, args.load, args.burst, args.steps, args.save_freq, args.eval_freq)

    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(best_dir, exist_ok=True)
    if args.resume and C.SIM_PROFILE != "v10":
        raise SystemExit("正式 profile 不允许 --resume；断点续训只用于 v10 复现")

    train_env = ActionMasker(Monitor(EdgeOffloadEnv(seed=args.train_seed, load_mult=args.load, burst_mult=args.burst, mask_tf=args.mask_tf, delay_s=args.delay_s, noise=args.noise)), mask_fn)
    eval_env = ActionMasker(Monitor(EdgeOffloadEnv(seed=args.train_seed + 1, load_mult=args.load, burst_mult=args.burst, mask_tf=args.mask_tf, delay_s=args.delay_s, noise=args.noise)), mask_fn)
    _apply_deadline_rule()

    if args.resume:
        resume_path = find_latest_checkpoint(ckpt_dir) if args.resume == "latest" else args.resume
        logger.info("resume from %s", resume_path)
        model = MaskablePPO.load(resume_path, env=train_env)
        reset = False
    else:
        model = MaskablePPO(
            "MlpPolicy", train_env, verbose=0, seed=args.train_seed,
            n_steps=1024, batch_size=256, learning_rate=3e-4, gamma=0.95,
            policy_kwargs=dict(net_arch=[128, 128]),
        )
        reset = True

    # 观测/训练元数据：写入模型 zip（SB3 自定义属性可随 save/load 保留），
    # 评估侧据此选择 mask_tf 并在 obs_version 不符时拒绝加载。
    model.obs_meta = {
        "obs_version": OBS_VERSION,
        "mask_tf": bool(args.mask_tf),
        "train_delay_s": args.delay_s,
        "train_noise": args.noise,
        "train_seed": args.train_seed,
        "env_seed": args.train_seed,
        "eval_env_seed": args.train_seed + 1,
        "sb3_seed": args.train_seed,
        "steps": args.steps,
        "load_mult": args.load,
        "burst_mult": args.burst,
        "level_reward_mode": os.environ.get("LEVEL_REWARD_MODE", "penalty"),
        "l1_penalty": C.LEVELS["L1"]["weight"],
        **C.formal_meta(),
    }
    seed_manifest = {
        "train_seed": args.train_seed,
        "env_seed": args.train_seed,
        "eval_env_seed": args.train_seed + 1,
        "sb3_seed": args.train_seed,
        "numpy_global_seed": args.train_seed,
        "torch_global_seed": args.train_seed,
        "torch_initial_seed": int(__import__("torch").initial_seed()),
        "note": "SB3 MaskablePPO(seed=...) 统一设置 numpy/torch/action_space；env 首回合种子=seed0",
    }

    tracker = RewardTracker(file_logger)
    checkpoint_cb = CheckpointCallback(
        save_freq=args.save_freq, save_path=ckpt_dir,
        name_prefix=f"ppo_{args.tag}", verbose=0,
    )
    eval_cb = MaskableEvalCallback(
        eval_env, best_model_save_path=best_dir,
        log_path=os.path.join(out_dir, "eval"), eval_freq=args.eval_freq,
        n_eval_episodes=3, deterministic=True, verbose=0,
    )

    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=[tracker, checkpoint_cb, eval_cb],
                reset_num_timesteps=reset)
    duration = time.time() - t0
    logger.info("训练完成 duration=%.0fs", duration)

    # 最终模型 + 元数据
    final_path = os.path.join(SIM_DIR, "models", f"ppo_{args.tag}.zip")
    model.save(final_path)
    metadata = {
        "run_id": run_id, "tag": args.tag, "steps": args.steps,
        "load_mult": args.load, "burst_mult": args.burst,
        "save_freq": args.save_freq, "eval_freq": args.eval_freq,
        "duration_s": round(duration, 1), "resumed_from": args.resume, "mask_tf": args.mask_tf,
        "obs_version": OBS_VERSION,
        "reward_version": f"{model.obs_meta['level_reward_mode']}_L1x{C.LEVELS['L1']['weight']}",
        "obs_meta": model.obs_meta, "seed_manifest": seed_manifest,
        "core_sha256": C.core_sha256(), "code_sha256": C.code_sha256(),
        "versions": {"python": platform.python_version(),
                     "numpy": np.__version__,
                     "torch": __import__("torch").__version__,
                     "sb3_contrib": __import__("sb3_contrib").__version__},
        "train_seed": args.train_seed, "delay_s": args.delay_s, "noise": args.noise,
        "python": platform.python_version(), "platform": platform.platform(),
        "model_path": final_path, "checkpoints": ckpt_dir, "best_dir": best_dir,
        "command": " ".join(sys.argv),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        **C.formal_meta(),
    }
    json.dump(metadata, open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8"), indent=1)

    # 训练曲线（CSV + PNG 只从 CSV 数据画）
    with open(os.path.join(out_dir, "train_curve.csv"), "w", newline="", encoding="utf-8-sig") as f:
        import csv
        w = csv.writer(f)
        w.writerow(["steps", "ep_rew_mean_last20"])
        w.writerows(tracker.rows)
    if tracker.rows:
        steps = [r[0] for r in tracker.rows]
        rews = [r[1] for r in tracker.rows]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(steps, rews)
        ax.set_xlabel("训练步数")
        ax.set_ylabel("回合回报（最近20回合均值）")
        ax.set_title(f"MaskablePPO 训练曲线（load={args.load}x, burst={args.burst}x）")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "train_curve.png"), dpi=150)
        plt.close(fig)
        logger.info("reward_initial=%.2f reward_final=%.2f", tracker.rows[0][1], tracker.rows[-1][1])

    logger.info("model=%s", final_path)
    logger.info("artifacts=%s", out_dir)
    logger.info("checkpoints=%s", ckpt_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
