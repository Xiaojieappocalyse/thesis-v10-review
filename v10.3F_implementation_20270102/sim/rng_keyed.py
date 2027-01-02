# -*- coding: utf-8 -*-
"""v10.3-F keyed RNG（D4 P0-2）：随机数与执行顺序解耦。

key = (master_seed, event_type, task_id, event_id)，经 SHA-256 派生；
同 key 重复调用结果相同；不依赖调用顺序、策略动作路径或 variant。
"""
import hashlib
import random


def keyed_seed(master_seed, event_type, task_id, event_id=0):
    raw = f"{int(master_seed)}|{event_type}|{int(task_id)}|{int(event_id)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def keyed_random(master_seed, event_type, task_id, event_id=0):
    return random.Random(keyed_seed(master_seed, event_type, task_id, event_id))


def keyed_uniform(master_seed, event_type, task_id, event_id=0):
    return keyed_random(master_seed, event_type, task_id, event_id).random()
