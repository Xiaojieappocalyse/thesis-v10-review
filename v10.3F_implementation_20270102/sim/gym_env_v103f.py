# -*- coding: utf-8 -*-
"""v10.3-F 26D Gymnasium 环境（Day 2 实现）。

与旧 EdgeOffloadEnv(18D) 并存：旧类保留用于 18b 历史复现；本类为 v10.3-F 主实验入口。
- 观测：26D（obs_v103f），无 dim27/E2；
- 动作：0=local, 1=edge1, 2=edge2, 3=cloud；非法动作按 final_mask 记录并回退/置 unserved；
- 场景：E0/E1/E3/E4/E4-neutral；E3/E4/E4-neutral 使用 RunStateModel；
- 任务：可由外部注入（E4/E4-neutral 配对时共享不可变 trace）。
"""
import heapq
import hashlib
import os

import gymnasium as gym
import numpy as np

import config as C
from generator import generate
from env import service_time, energy_use
from obs_view import Chain, PoolFeat, feat_at
from obs_v103f import (OBS_DIM_V103F, OBS_SCHEMA_HASH,
                       build_obs_vector_v103f, scenario_obs_state)
from load_state_model import RunStateModel
from business_mask import final_mask, legal_actions
from load_view import LoadView

SCENARIOS = ("E0", "E1", "E3", "E4", "E4-neutral")
LAYERS = ("local", "edge1", "edge2", "cloud")


class EdgeOffloadEnvV103F(gym.Env):
    metadata = {"v103f": True, "obs_version": "26d-v10.3F"}

    def __init__(self, seed=0, load_mult=2.0, burst_mult=3.0, mask_tf=False,
                 delay_s=0.0, noise=0.0, scenario="E4", state_model=None,
                 tasks_override=None, info_mode="train"):
        super().__init__()
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario: {scenario!r}")
        self.seed0 = int(seed)
        self.mask_tf = bool(mask_tf)
        self.delay_s = float(delay_s)
        self.noise = float(noise)
        self.load_mult = load_mult
        self.burst_mult = burst_mult
        self.scenario = scenario
        self.info_mode = info_mode
        self.level_reward_mode = os.environ.get("LEVEL_REWARD_MODE", "penalty")
        self.observation_space = gym.spaces.Box(
            low=-10, high=10, shape=(OBS_DIM_V103F,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(4)
        self.obs_version = "26d-v10.3F"
        self.obs_schema_hash = OBS_SCHEMA_HASH
        self._tasks_override = tasks_override
        if scenario in ("E3", "E4", "E4-neutral"):
            # 外部注入 state_model（E4/E4-neutral 配对）或显式创建；generator 本身不会静默兜底
            self.state_model = state_model if state_model is not None else RunStateModel(seed=self.seed0)
        else:
            self.state_model = None
        self._episode = -1
        self.chains = None
        self._events = None
        self.view = None
        self.tasks = []
        self.i = 0

    def _new_tasks(self):
        self._episode += 1
        if self._tasks_override is not None:
            return list(self._tasks_override)
        return generate(self.seed0 * 1000 + self._episode,
                        load_mult=self.load_mult, burst_mult=self.burst_mult,
                        scenario=self.scenario, state_model=self.state_model)

    def _place(self, task, layer):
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

    def _state_at(self, t):
        return scenario_obs_state(self.scenario, self.state_model, t)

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
        state = self._state_at(now)
        return build_obs_vector_v103f(t, feats, state=state, mask_tf=self.mask_tf,
                                      progress=progress, scenario=self.scenario)

    def reset(self, seed=None, options=None):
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
            self.view.record(0.0, {name: PoolFeat(0.0, 0.0, 0.0) for name in self.chains})
        else:
            self.view = None
        return self._obs(), {"scenario": self.scenario, "obs_version": self.obs_version,
                             "obs_schema_hash": self.obs_schema_hash}

    def action_masks(self):
        t = self.tasks[self.i]
        return final_mask(t, scenario=self.scenario, state=self._state_at(t.arrival))

    def _state_info(self, t):
        s = self._state_at(t)
        return {"state_t": s.t, "load_index": s.load_index,
                "grid_load_level": s.grid_load_level,
                "fault_state": s.fault_state, "state": s.state}

    def step(self, action):
        task = self.tasks[self.i]
        mask = self.action_masks()
        requested = int(action)
        legal = legal_actions(mask)
        forced_fallback = False
        rejection_reason = ""
        unserved = False
        if 0 <= requested < 4 and bool(mask[requested]):
            executed = requested
        else:
            rejection_reason = "illegal_requested_action"
            if legal:
                executed = int(legal[0])
                forced_fallback = True
            else:
                executed = None
                unserved = True
                rejection_reason = "no_legal_action"

        if unserved:
            lat = float("inf")
            layer = None
            reward = -float(C.LEVELS[task.level]["weight"])
        else:
            layer = LAYERS[executed]
            start, svc = self._place(task, layer)
            lat = start - task.arrival + svc
            w = C.LEVELS[task.level]["weight"] if self.level_reward_mode == "whole" else 1.0
            if lat <= task.deadline:
                reward = w * ((1.0 - lat / task.deadline) - C.W_ENERGY * energy_use(task, layer, svc) / 1000.0)
            else:
                reward = -C.LEVELS[task.level]["weight"]
        info = {
            "task_id": task.tid, "scenario": self.scenario,
            "seed": self.seed0, "episode_id": self._episode,
            "simulation_step": self.i,
            "mask_source": "final_mask",
            "requested_action": requested,
            "executed_action": -1 if executed is None else int(executed),
            "forced_fallback": bool(forced_fallback),
            "rejection_reason": rejection_reason,
            "fallback_reason_code": rejection_reason if forced_fallback else "",
            "unserved": bool(unserved),
            "action_mask": mask.astype(int).tolist(),
            "environment_state_hash": hashlib.sha256(
                f"{self.seed0}|{self._episode}|{self.i}|{task.tid}|{task.arrival:.9f}|"
                f"{','.join(map(str, mask.astype(int).tolist()))}".encode("utf-8")).hexdigest(),
            "latency": None if lat == float("inf") else float(lat),
            "layer": layer,
            **self._state_info(task.arrival),
        }
        self.i += 1
        done = self.i >= len(self.tasks)
        if done:
            # 任务流耗尽属于 episode 终止（terminated=True），不是时间上限截断；
            # 避免 SB3 将 truncation 当 bootstrap 而 next_action_mask 无合法动作。
            info["next_action_mask"] = [False, False, False, False]
            return np.zeros(OBS_DIM_V103F, dtype=np.float32), float(reward), True, False, info
        info["next_action_mask"] = self.action_masks().astype(int).tolist()
        return self._obs(), float(reward), False, False, info
