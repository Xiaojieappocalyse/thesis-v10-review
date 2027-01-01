# -*- coding: utf-8 -*-
"""日志统一入口（替代 print，遵循代码规范 v2 第二节）。

用法：
    from log_utils import setup_logging
    logger = setup_logging("train_ppo", log_dir)
    logger.info("steps=%d reward=%.2f", n, r)
"""
import logging
import os
import sys


def setup_logging(name: str, log_dir: str = None, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:  # 防止重复挂 handler
        return logger
    logger.setLevel(level)
    logger.propagate = False
    fmt = logging.Formatter("[%(asctime)s][%(levelname)s][%(name)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        file_handler = logging.FileHandler(os.path.join(log_dir, f"{name}.log"), encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    return logger
