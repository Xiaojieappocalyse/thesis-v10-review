# -*- coding: utf-8 -*-
"""Gymnasium 环境包装 v5（多边缘，v11 P0-1 因果观测）。

口径与 env.py 一致（最早可用槽位分配）。状态 18 维：任务属性 + 双边缘/云负载；
动作 4 个：0=本地轻量规则（仅合法组合）、1=边缘1、2=边缘2、3=云（动作掩码过滤）。
奖励：时延效用（1 − lat/deadline）− 能耗权重；超期按等级加权（L1/L2）。
观测：训练、完美评估、受限评估共用 obs_view；训练侧用每槽位预约链计算
(busy_frac, pending, min_avail_rel)，第 18 维为墙钟进度 now/7200。
"""
import heapq
import os

import gymnasium as gym
import numpy as np

import config as C
from generator import generate
from env import service_time, energy_use
from obs_view import Chain, PoolFeat, feat_at, build_obs_vector
from load_view import LoadView

TYPE_IDX = {"alarm": 0, "inspection": 1, "qa": 2}


class EdgeOffloadEnv(gym.Env):
    N_STEPS = 1200   # 旧版截断；v11 用全时域回合（O2），仅保留常量兼容

    def __init__(self, seed=0, load_mult=2.0, burst_mult=3.0, mask_tf=False,
                 delay_s=0.0, noise=0.0):
        super().__init__()
        self.seed0 = seed
        self.mask_tf = mask_tf  # 对照臂：tf 维置常数（用于归因实验）
        self.delay_s = float(delay_s)
        self.noise = float(noise)
        self.load_mult = load_mult
        self.burst_mult = burst_mult
        self.level_reward_mode = os.environ.get("LEVEL_REWARD_MODE", "penalty")  # penalty | whole
        self.observation_space = gym.spaces.Box(low=-10, high=10, shape=(18,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(4)
        self._episode = -1
        self.chains = None
        self._events = None
        self.view = None

    def _new_tasks(self):
        self._episode += 1
        return generate(self.seed0 * 1000 + self._episode,
                        load_mult=self.load_mult, burst_mult=self.burst_mult)

    def _place(self, task, layer):
        """按最早可用槽位分配；返回 (start, svc)。"""
        if layer == "local":
            return task.arrival, C.LOCAL_RULE_LATENCY
        if layer == "edge1":
            avail = self.edge_avail[0]
        elif layer == "edge2":
            avail = self.edge_avail[1]
        else:
            avail = self.cloud_avail
        j = int(np.argmin(avail))
        start = max(task.arrival, float(avail[j]))
        active = int((avail > start).sum()) + 1
        svc = service_time(task, layer, active)
        end = start + svc
        avail[j] = end
        self.chains[layer][j].add(task.arrival, start, end)
        heapq.heappush(self._events, (end, layer, j))
        return start, svc

    def _feats(self, now):
        return {name: feat_at(ch, now) for name, ch in self.chains.items()}

    def _obs(self):
        t = self.tasks[self.i]
        now = t.arrival
        if self.view is None:
            feats = self._feats(now)
        else:
            while self._events and self._events[0][0] <= now:
                end, _layer, _j = heapq.heappop(self._events)
                self.view.record(end, self._feats(end))
            self.view.record(now, self._feats(now))
            feats = self.view.query(now)
        progress = now / (C.SIM_HOURS * 3600.0)
        return build_obs_vector(t, feats, mask_tf=self.mask_tf, progress=progress)

    def reset(self, seed=None, options=None):
        # 首回合无显式 seed 时用 seed0，保证噪声流可复现；后续 reset(None) 延续流。
        if seed is None and getattr(self, "_np_random", None) is None:
            seed = self.seed0
        super().reset(seed=seed)
        self.tasks = self._new_tasks()
        self.i = 0
        self.edge_avail = [np.zeros(k) for k in C.EDGE_SLOTS]
        self.cloud_avail = np.zeros(C.CLOUD_SLOTS)
        self.chains = {
            "edge1": [Chain() for _ in range(C.EDGE_SLOTS[0])],
            "edge2": [Chain() for _ in range(C.EDGE_SLOTS[1])],
            "cloud": [Chain() for _ in range(C.CLOUD_SLOTS)],
        }
        self._events = []
        if self.delay_s > 0 or self.noise > 0:
            self.view = LoadView(self.delay_s, self.noise, rng=self.np_random)
            # R8：t=0 的初始空状态；now<delay 时不能回退到最新快照
            self.view.record(0.0, {name: PoolFeat(0.0, 0.0, 0.0) for name in self.chains})
        else:
            self.view = None
        return self._obs(), {}

    def action_masks(self):
        t = self.tasks[self.i]
        return np.array([bool(t.local_rule_ok), True, True, True])

    def step(self, action):
        task = self.tasks[self.i]
        executed = int(action)
        if task.local_rule_ok is False and executed == 0:
            executed = 1  # 安全兜底（正常由掩码拦截）
        layer = ("local", "edge1", "edge2", "cloud")[executed]
        start, svc = self._place(task, layer)
        lat = start - task.arrival + svc
        w = C.LEVELS[task.level]["weight"] if self.level_reward_mode == "whole" else 1.0
        if lat <= task.deadline:
            reward = w * ((1.0 - lat / task.deadline) - C.W_ENERGY * energy_use(task, layer, svc) / 1000.0)
        else:
            reward = -C.LEVELS[task.level]["weight"]  # 等级加权违约惩罚：L1=−k, L2=−1
        info = {"executed_action": executed}
        self.i += 1
        done = self.i >= len(self.tasks)
        if done:
            # 全时域回合结束：时间上限截断，SB3 可做截断自举
            return np.zeros(18, dtype=np.float32), reward, False, True, info
        return self._obs(), reward, False, False, info
