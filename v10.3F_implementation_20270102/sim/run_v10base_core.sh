#!/usr/bin/env bash
# v10base 核心评估流水线（2026-12-05，18 维 + 统一 −1）
set -e
cd "$(dirname "$0")"

echo "[1/4] dev 14 格"
python evaluate_all.py --model models/ppo_v10base.zip \
  --loads 1,1.5,2,2.5,3,4,5 --bursts 1,3 --seeds 1-30 --tag dev_v10base

echo "[2/4] 三臂（arm0/arm1/arm2，v10b_r 统一 −1）"
python three_arm.py \
  --models models/ppo_v10b_r_42.zip,models/ppo_v10b_r_43.zip,models/ppo_v10b_r_44.zip,models/ppo_v10b_r_45.zip,models/ppo_v10b_r_46.zip \
  --seeds 30

echo "[3/4] 零样本 PPO（v10base）"
python zero_shot_eval.py --model models/ppo_v10base.zip --seeds 30

echo "[4/4] held-out（v10base）"
python evaluate_all.py --model models/ppo_v10base.zip \
  --loads 2.7,3.5 --bursts 2 --seeds 31-60 --tag heldout_v10base

echo "CORE_V10BASE_DONE"
