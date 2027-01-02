# -*- coding: utf-8 -*-
"""v10.3-F Mask-aware DQN（D3-2）。

- 在线动作选择：epsilon 分支只在合法动作中随机；greedy 分支对 Q 值应用 mask；
- Replay：每条 transition 记录下一状态 next_action_mask；target argmax 前屏蔽非法动作；
- 训练环境必须在 step() info 中提供 next_action_mask（见 gym_env_v103f.py）。
"""
from collections import namedtuple

import numpy as np
import torch as th
import torch.nn.functional as F
from stable_baselines3 import DQN
from stable_baselines3.common.buffers import ReplayBuffer

MaskedReplayBufferSamples = namedtuple(
    "MaskedReplayBufferSamples",
    ["observations", "actions", "next_observations", "dones", "rewards",
     "next_action_masks"],
)


class MaskedReplayBuffer(ReplayBuffer):
    def __init__(self, buffer_size, observation_space, action_space, device="auto",
                 n_envs=1, optimize_memory_usage=False, handle_timeout_termination=True):
        if optimize_memory_usage:
            raise ValueError("MaskedReplayBuffer 不支持 optimize_memory_usage=True")
        super().__init__(buffer_size, observation_space, action_space, device,
                         n_envs=n_envs, optimize_memory_usage=False,
                         handle_timeout_termination=handle_timeout_termination)
        self.next_action_masks = np.zeros(
            (self.buffer_size, self.n_envs, int(action_space.n)), dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, infos):
        idx = self.pos
        masks = []
        for info in infos:
            m = info.get("next_action_mask")
            if m is None:
                raise RuntimeError("MaskedReplayBuffer: info 缺少 next_action_mask")
            masks.append([float(x) for x in m])
        super().add(obs, next_obs, action, reward, done, infos)
        self.next_action_masks[idx] = np.asarray(
            masks, dtype=np.float32).reshape(self.n_envs, int(self.action_space.n))

    def sample(self, batch_size, env=None):
        if self.full:
            batch_inds = np.random.randint(0, self.buffer_size, size=batch_size)
        else:
            batch_inds = np.random.randint(0, max(self.pos, 1), size=batch_size)
        env_indices = np.random.randint(0, self.n_envs, size=(len(batch_inds),))
        observations = self._normalize_obs(self.observations[batch_inds, env_indices, :], env)
        actions = self.actions[batch_inds, env_indices, :]
        next_obs = self._normalize_obs(self.next_observations[batch_inds, env_indices, :], env)
        dones = (self.dones[batch_inds, env_indices] *
                 (1 - self.timeouts[batch_inds, env_indices])).reshape(-1, 1)
        rewards = self._normalize_reward(
            self.rewards[batch_inds, env_indices].reshape(-1, 1), env)
        masks = self.next_action_masks[batch_inds, env_indices, :]
        return MaskedReplayBufferSamples(
            self.to_torch(observations),
            self.to_torch(actions),
            self.to_torch(next_obs),
            self.to_torch(dones),
            self.to_torch(rewards),
            self.to_torch(masks),
        )


class MaskedDQN(DQN):
    def __init__(self, policy, env, replay_buffer_class=None, **kwargs):
        if replay_buffer_class is None:
            replay_buffer_class = MaskedReplayBuffer
        super().__init__(policy, env, replay_buffer_class=replay_buffer_class, **kwargs)

    def _store_transition(self, replay_buffer, buffer_action, new_obs, reward, dones, infos):
        if any("executed_action" not in info for info in infos):
            raise RuntimeError("MaskedDQN: info 缺少 executed_action")
        if any("next_action_mask" not in info for info in infos):
            raise RuntimeError("MaskedDQN: info 缺少 next_action_mask")
        executed = np.asarray([int(info["executed_action"]) for info in infos],
                              dtype=np.asarray(buffer_action).dtype)
        if np.any(executed < 0):
            raise RuntimeError("MaskedDQN: unserved 任务 (executed_action=-1) 不可进入训练")
        executed = executed.reshape(np.asarray(buffer_action).shape)
        super()._store_transition(replay_buffer, executed, new_obs, reward, dones, infos)

    def _env_masks(self):
        if self.env is None:
            return None
        try:
            masks = self.env.env_method("action_masks")
        except Exception:
            return None
        arr = np.asarray([np.asarray(m, dtype=bool) for m in masks])
        return arr

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        obs = np.asarray(observation)
        single = obs.ndim == 1
        obs_b = obs.reshape(1, -1) if single else obs
        n = obs_b.shape[0]
        masks = self._env_masks()
        if masks is None or masks.shape[0] != n:
            masks = np.ones((n, self.action_space.n), dtype=bool)
        # 探索分支：只在合法动作中采样
        if not deterministic and np.random.rand() < self.exploration_rate:
            actions = []
            for i in range(n):
                legal = np.flatnonzero(masks[i])
                if len(legal) == 0:
                    actions.append(0)
                else:
                    actions.append(int(legal[np.random.randint(len(legal))]))
            action = np.asarray(actions, dtype=np.int64)
        else:
            with th.no_grad():
                obs_t, _ = self.policy.obs_to_tensor(observation)
                q = self.q_net(obs_t)
                m = th.as_tensor(masks, device=q.device, dtype=th.bool)
                q = q.masked_fill(~m, float("-inf"))
                # 无合法动作时（不应出现在训练任务流）返回 0，由 env 记录 unserved
                any_legal = m.any(dim=1)
                q = th.where(any_legal.unsqueeze(1), q, th.zeros_like(q))
                action = q.argmax(dim=1).cpu().numpy()
        if single:
            return action[0], state
        return action, state

    def train(self, gradient_steps, batch_size=100):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if hasattr(replay_data, "discounts") else self.gamma
            with th.no_grad():
                next_q = self.q_net_target(replay_data.next_observations)
                masks = replay_data.next_action_masks.bool()
                any_legal = masks.any(dim=1)
                # 非终止状态若下一状态无任何合法动作，不能静默按 0 bootstrap；
                # 必须由环境/预注册明确定义（当前任务流 edges 始终合法，不应出现）。
                nonterminal_no_legal = (~any_legal) & (replay_data.dones.flatten() < 0.5)
                if bool(nonterminal_no_legal.any()):
                    raise RuntimeError(
                        "MaskedDQN: nonterminal next state has no legal action; "
                        "define unserved/terminal semantics before training")
                next_q = next_q.masked_fill(~masks, float("-inf"))
                next_q = next_q.max(dim=1)[0]
                # 终止且无合法 next mask：bootstrap=0，仅目标=reward（标准 terminal 语义）
                next_q = th.where(any_legal, next_q, th.zeros_like(next_q))
                next_q = next_q.reshape(-1, 1)
                target_q = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q
            current_q = self.q_net(replay_data.observations)
            current_q = th.gather(current_q, dim=1, index=replay_data.actions.long())
            loss = F.smooth_l1_loss(current_q, target_q)
            losses.append(loss.item())
            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))


def masked_target_max(next_q_values, next_action_masks, dones=None):
    """对 next Q [B,A] 应用 [B,A] mask 后求 max。

    全 False mask 仅在 done=1（terminal）时允许取 0；非终止且全 False 明确报错，
    禁止无条件把无合法动作状态当零价值。
    """
    q = th.as_tensor(next_q_values, dtype=th.float32)
    m = th.as_tensor(next_action_masks, dtype=th.bool)
    any_legal = m.any(dim=1)
    if dones is None:
        d = th.ones(q.shape[0], dtype=th.float32)
    else:
        d = th.as_tensor(dones, dtype=th.float32).reshape(-1)
    if bool(((~any_legal) & (d < 0.5)).any()):
        raise ValueError("nonterminal state with all-False mask; define bootstrap semantics")
    q = q.masked_fill(~m, float("-inf")).max(dim=1)[0]
    return th.where(any_legal, q, th.zeros_like(q))
