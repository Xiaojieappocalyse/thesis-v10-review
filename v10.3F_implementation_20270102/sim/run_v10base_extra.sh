#!/usr/bin/env bash
# v10base 扩展实验（2026-12-05）：DQN、EMA、噪声敏感性、held-out 扰动
set -e
cd "$(dirname "$0")"

echo "[1/4] DQN 训练（统一 −1）"
L1_PENALTY=1 python train_dqn.py --steps 200000 --load 2.5 --burst 3.0 --tag v10 --train-seed 42

echo "[2/4] DQN vs PPO 对比"
python dqn_compare.py --dqn models/dqn_v10.zip --ppo models/ppo_v10base.zip --seeds 30

echo "[3/4] EMA 滤波贪心（v10b_r）"
python ema_arm.py \
  --models models/ppo_v10b_r_42.zip,models/ppo_v10b_r_43.zip,models/ppo_v10b_r_44.zip,models/ppo_v10b_r_45.zip,models/ppo_v10b_r_46.zip \
  --seeds 30

echo "[4/4] 噪声敏感性 + held-out 扰动"
python noise_sensitivity.py \
  --models models/ppo_v10b_r_42.zip,models/ppo_v10b_r_43.zip,models/ppo_v10b_r_44.zip,models/ppo_v10b_r_45.zip,models/ppo_v10b_r_46.zip \
  --seeds 30
python heldout_perturb.py --model models/ppo_v10base.zip --seeds 31-60

echo "EXTRA_V10BASE_DONE"
