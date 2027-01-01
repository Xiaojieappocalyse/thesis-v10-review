# -*- coding: utf-8 -*-
"""负载观测包络 LoadView（A1.1，v11 P0-1）。

与 gym_env 共用 obs_view 的特征定义：快照存 (busy_frac, pending, min_avail_rel)，
延迟 Δ 取 t−Δ 的最近快照，min_avail_rel 按快照距今时间老化，再对三个归一化特征
施加 ±noise 乘性扰动。绝对时间戳不参与抖动。
"""
import bisect
import random

from obs_view import LAYERS, PoolFeat, apply_noise


class LoadView:
    def __init__(self, delay_s: float = 0.0, noise: float = 0.0, rng=None):
        self.delay_s = float(delay_s)
        self.noise = float(noise)
        if rng is None:
            self.rng = random.Random(0)
        elif isinstance(rng, int):
            self.rng = random.Random(rng)
        else:
            self.rng = rng          # gym 的 np_random / random.Random 均可
        self._ts = []               # 递增时间
        self._fs = []               # 对应 PoolFeat dict

    def record(self, t: float, feats: dict):
        """调用方按时间递增调用；首个快照约定为 t=0 的初始空状态。"""
        t = float(t)
        if self._ts and t < self._ts[-1]:
            raise ValueError(f"LoadView.record 时间倒退: {t} < {self._ts[-1]}")
        self._ts.append(t)
        self._fs.append(feats)

    def query(self, now: float) -> dict:
        """返回 t ≤ now−delay 的最近快照（带噪声与老化）；无快照时返回全 0。"""
        if not self._ts:
            z = PoolFeat(0.0, 0.0, 0.0)
            return {layer: z for layer in LAYERS}
        i = max(bisect.bisect_right(self._ts, now - self.delay_s) - 1, 0)
        age = now - self._ts[i]
        out = {}
        for layer in LAYERS:
            f = self._fs[i].get(layer, PoolFeat(0.0, 0.0, 0.0))
            aged = PoolFeat(f.busy_frac, f.pending,
                            max(0.0, f.min_avail_rel - age))
            out[layer] = apply_noise(aged, self.rng, self.noise)
        return out
