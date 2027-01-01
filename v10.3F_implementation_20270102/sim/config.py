# -*- coding: utf-8 -*-
"""仿真参数配置 v8（trace 驱动 token 分布 + 云网络开销，2026-11-30）

所有数值为文献量级占位，正式版由云 GPU 标定覆盖。
v3 变更：单边缘 → 多边缘（EDGE_SLOTS 每节点槽位组），任务到各边缘的传输代价不同。
"""
from dataclasses import dataclass
import os


@dataclass(frozen=True)
class TaskTypeCfg:
    key: str
    name: str
    data_bytes: tuple      # 数据量范围（字节）
    input_tokens: tuple    # 输入 token（文本+视觉）
    output_tokens: tuple   # 输出 token
    deadline_range: tuple  # 时延等级内采样范围（秒）
    level: str             # L1=秒级，L2=可容忍
    local_rule_ok: bool    # 本地轻量规则是否合法


TASK_TYPES = {
    "alarm": TaskTypeCfg("alarm", "告警研判", (10_000, 40_000), (300, 1200), (40, 80),
                         (2.0, 5.0), "L1", True),
    "inspection": TaskTypeCfg("inspection", "巡检图像", (800_000, 3_000_000), (800, 2200), (40, 100),
                              (4.0, 7.0), "L1", False),
    "qa": TaskTypeCfg("qa", "知识问答", (5_000, 20_000), (400, 1200), (300, 800),
                      (20.0, 60.0), "L2", False),
}

# ---- 口径 profile（v11 P0-5）：v11=正式 estimate/calibrated/1.5；v10=复现旧结果 ----
_V10_COMPAT = os.environ.get("V10_COMPAT", "0").strip().lower() not in ("", "0", "false", "no")
SIM_PROFILE = os.environ.get("SIM_PROFILE", "v10" if _V10_COMPAT else "v11").strip()
if _V10_COMPAT and SIM_PROFILE != "v10":
    raise ValueError("V10_COMPAT=1 与 SIM_PROFILE!=v10 互斥；v10 复现请只设 V10_COMPAT=1")
if SIM_PROFILE not in ("v11", "v11_oracle", "v10"):
    raise ValueError(f"unknown SIM_PROFILE: {SIM_PROFILE!r}（可选 v11 / v11_oracle / v10）")
_PROFILE_MODE = {"v11": "estimate", "v11_oracle": "oracle", "v10": "oracle"}
_L1_DEFAULT = "2.0" if SIM_PROFILE == "v10" else "1.0"

LEVELS = {
    "L1": {"name": "秒级（研判/巡检）", "weight": float(os.environ.get("L1_PENALTY", _L1_DEFAULT))},  # 违约惩罚 = k×L2
    "L2": {"name": "可容忍（问答）", "weight": 1.0},
}

# ---- 链路 ----
R_UP_BPS = 20e6            # 终端上行 (bit/s)
R_DOWN_BPS = 50e6
WAN_RTT = 0.06             # 云侧单程 RTT (s)

# ---- 边缘（多节点：每节点独立槽位；任务到各节点传输代价 = 基础时延 × tf_i）----
# v11：按节点异构（edge1=Nano 1 槽、edge2=NX 2 槽）。默认值与 v10 相同，保证旧结果可复现。
EDGE_SLOTS = (1, 2)        # 每个边缘节点的并发槽位（异构边缘：1 槽/2 槽）
EDGE_M = len(EDGE_SLOTS)
TF_RANGE = (0.75, 1.25)    # 任务到边缘节点的距离因子范围
EDGE_PREFILL_TPS = {"edge1": 2000.0, "edge2": 2000.0}  # prefill 速率 (tok/s)，量级占位
EDGE_DECODE_TABLE = {
    "edge1": {1: 0.020, 2: 0.028, 3: 0.035, 4: 0.042, 6: 0.055, 8: 0.070},
    "edge2": {1: 0.020, 2: 0.028, 3: 0.035, 4: 0.042, 6: 0.055, 8: 0.070},
}

# ---- 云端（大模型）----
CLOUD_SLOTS = 4            # 云侧并发槽位（调低制造云拥塞）
# v11：按任务类别分表（text=告警/问答，image=巡检）；默认两类别相同，保证 v10 复现。
CLOUD_PREFILL_TPS = {"text": 4000.0, "image": 4000.0}
CLOUD_DECODE_TABLE = {
    "text": {1: 0.018, 4: 0.022, 8: 0.028, 16: 0.040},
    "image": {1: 0.018, 4: 0.022, 8: 0.028, 16: 0.040},
}
CLOUD_OUTPUT_MULT = 1.2    # 云端输出更长
CLOUD_NET_RANGE = (0.5, 1.5)  # 云路径网络开销(s)：文献实测云端端到端网络项 0.5~2s（INAR-VL 2026）

# ---- 能耗模型（功率×时长，文献量级占位）----
P_TX = 1.0        # W 终端上行发射
P_EDGE = {"edge1": 120.0, "edge2": 120.0}  # W 边缘服务器（默认 v10 占位；标定后按 Orin 模块改）
P_CLOUD = 300.0   # W 云端（分摊）
P_LOCAL = 5.0     # W 本地规则
W_ENERGY = 0.05   # 奖励中能耗权重（每 kJ）

# ---- 本地轻量规则 ----
LOCAL_RULE_LATENCY = 0.08  # 秒（阈值判断/轻量分类）
LOCAL_RULE_PROB = 0.5      # 告警任务具备本地轻量规则的终端比例（任务×终端能力矩阵）

# ---- 到达过程（合成双峰 NHPP + 班次批量 + 告警簇）----
SIM_START_HOUR = 9.0       # 仿真起点（早高峰）
SIM_HOURS = 2.0
ALARM_LAMBDA = 0.35        # 告警到达率基线 (个/s)，乘形态系数
QA_LAMBDA = 0.02           # 问答到达率基线 (个/s)
INSPECTION_BATCH_EVERY_S = 900   # 巡检每 15 分钟一批
INSPECTION_BATCH_SIZE = (8, 12)  # 每批 8~12 个任务（班次批量）
FLUCT_GAIN = 0.5           # 到达强度受 UK-DALE 负荷波动强度调制（公开负荷数据驱动，见 generate 注释）

# ---- v11：输出长度估计（策略侧可见；真值 output_tokens 只在 env/奖励/指标使用）----
# oracle=复现 v10（策略用真值，仅作消融）；estimate=正式口径（策略用条件均值）。
OUTPUT_LENGTH_MODE = os.environ.get("OUTPUT_LENGTH_MODE", _PROFILE_MODE[SIM_PROFILE])
# 主协议：区间均匀任务模型下，输入与输出独立 → 条件均值退化为类型均值。
# 如需按输入分箱，把值改为 {"bins": [[lo, hi, est], ...], "default": est}；
# trace 经验分布敏感性实验只需替换本表，不改策略代码。
OUTPUT_EST_TABLE = {
    "alarm": 60.0,       # (40+80)/2
    "inspection": 70.0,  # (40+100)/2
    "qa": 550.0,         # (300+800)/2
}
DEADLINE_MIN_FACTOR = float(os.environ.get(
    "DEADLINE_MIN_FACTOR", "1.15" if SIM_PROFILE == "v10" else "1.5"))
# legacy=v10 原区间；calibrated=按标定下界复核（见预注册 §四）
DEADLINE_RULE = os.environ.get(
    "DEADLINE_RULE", "legacy" if SIM_PROFILE == "v10" else "calibrated")
DEADLINE_RANGE_OVERRIDE = {}
DEADLINE_RANGE_BY_LOCAL = {}   # {(type_key, local_ok): (lo, hi)}，calibrated 口径
DEADLINE_FLOOR = {}            # {(type_key, local_ok): lb*F}
CALIB_PATH = None
CALIB_SHA256 = None
CALIB_SHA256_PIN = "0c4c331b1e8974592bf61e53d790d63cffeadd512ec1193eb36e28e4357df677"


def estimate_output(type_key: str, input_tokens: float) -> float:
    """策略侧输出长度估计 E[output | type, input bin]（主协议退化为类型均值）。"""
    val = OUTPUT_EST_TABLE.get(type_key)
    if val is None:
        cfg = TASK_TYPES[type_key]
        return 0.5 * (cfg.output_tokens[0] + cfg.output_tokens[1])
    if isinstance(val, dict):
        for lo, hi, est in val.get("bins", []):
            if lo <= input_tokens < hi:
                return float(est)
        cfg = TASK_TYPES[type_key]
        return float(val.get("default", 0.5 * (cfg.output_tokens[0] + cfg.output_tokens[1])))
    return float(val)


def cloud_kind(type_key: str) -> str:
    """云侧参数类别：巡检走 image（视觉编码），其余走 text。"""
    return "image" if type_key == "inspection" else "text"


def cloud_prefill_tps(type_key: str) -> float:
    return CLOUD_PREFILL_TPS[cloud_kind(type_key)]


def cloud_decode_table(type_key: str) -> dict:
    return CLOUD_DECODE_TABLE[cloud_kind(type_key)]


def set_output_length_mode(mode: str) -> None:
    global OUTPUT_LENGTH_MODE
    if mode not in ("oracle", "estimate"):
        raise ValueError(f"unknown OUTPUT_LENGTH_MODE: {mode}")
    OUTPUT_LENGTH_MODE = mode


def set_deadline_min_factor(x: float) -> None:
    global DEADLINE_MIN_FACTOR
    DEADLINE_MIN_FACTOR = float(x)


def _validate_calib(cal: dict) -> None:
    """calib_v11.json 结构校验：缺段/槽位不在表里/空表直接报错。"""
    need = [("edge", "slots"), ("edge", "prefill_tps"), ("edge", "decode_table"), ("edge", "power_w"),
            ("cloud", "slots"), ("cloud", "prefill_tps"), ("cloud", "decode_table"),
            ("cloud", "power_w"), ("cloud", "output_mult"), ("cloud", "net_range_s"),
            ("local", "latency_s"), ("local", "power_w")]
    missing = [f"{s}.{k}" for s, k in need if k not in cal.get(s, {})]
    if missing:
        raise ValueError(f"calib 缺少必填段: {missing}")
    for name, slots in cal["edge"]["slots"].items():
        if str(slots) not in cal["edge"]["decode_table"].get(name, {}):
            raise ValueError(f"edge.{name} 槽位数 {slots} 不在 decode_table 里")
    if str(int(cal["cloud"]["slots"])) not in cal["cloud"]["decode_table"].get("text", {}):
        raise ValueError("cloud 槽位数不在 decode_table.text 里")
    for kind in ("text", "image"):
        if not cal["cloud"]["decode_table"].get(kind):
            raise ValueError(f"cloud.decode_table.{kind} 为空")


def load_calibration(path: str) -> dict:
    """把 calib_v11.json 写入模块全局（v11 正式参数）；返回原 dict 供 metadata 记录。

    只覆盖 JSON 中出现的字段；未出现的保持默认（便于分阶段标定）。
    """
    import hashlib
    import json
    with open(path, encoding="utf-8") as f:
        cal = json.load(f)
    _validate_calib(cal)
    global EDGE_SLOTS, EDGE_M, EDGE_PREFILL_TPS, EDGE_DECODE_TABLE, P_EDGE
    global CLOUD_SLOTS, CLOUD_PREFILL_TPS, CLOUD_DECODE_TABLE, CLOUD_OUTPUT_MULT, CLOUD_NET_RANGE, P_CLOUD
    global LOCAL_RULE_LATENCY, P_LOCAL, CALIB_PATH, CALIB_SHA256
    CALIB_PATH = os.path.abspath(path)
    CALIB_SHA256 = hashlib.sha256(open(path, "rb").read()).hexdigest()
    edge = cal.get("edge", {})
    if "slots" in edge:
        s = edge["slots"]
        EDGE_SLOTS = (int(s.get("edge1", EDGE_SLOTS[0])), int(s.get("edge2", EDGE_SLOTS[1])))
        EDGE_M = len(EDGE_SLOTS)
    if "prefill_tps" in edge:
        EDGE_PREFILL_TPS = {k: float(v) for k, v in edge["prefill_tps"].items()}
    if "decode_table" in edge:
        EDGE_DECODE_TABLE = {k: {int(kk): float(vv) for kk, vv in v.items()}
                             for k, v in edge["decode_table"].items()}
    if "power_w" in edge:
        P_EDGE = {k: float(v) for k, v in edge["power_w"].items()}
    cloud = cal.get("cloud", {})
    if "slots" in cloud:
        CLOUD_SLOTS = int(cloud["slots"])
    if "prefill_tps" in cloud:
        p = cloud["prefill_tps"]
        if isinstance(p, dict):
            CLOUD_PREFILL_TPS = {k: float(v) for k, v in p.items()}
        else:
            CLOUD_PREFILL_TPS = {"text": float(p), "image": float(p)}
    if "decode_table" in cloud:
        d = cloud["decode_table"]
        if d and isinstance(next(iter(d.values())), dict):
            CLOUD_DECODE_TABLE = {kind: {int(k): float(v) for k, v in tab.items()}
                                  for kind, tab in d.items()}
        else:
            tab = {int(k): float(v) for k, v in d.items()}
            CLOUD_DECODE_TABLE = {"text": dict(tab), "image": dict(tab)}
    if "power_w" in cloud:
        P_CLOUD = float(cloud["power_w"])
    if "output_mult" in cloud:
        CLOUD_OUTPUT_MULT = float(cloud["output_mult"])
    if "net_range_s" in cloud:
        CLOUD_NET_RANGE = tuple(float(x) for x in cloud["net_range_s"])
    local = cal.get("local", {})
    if "latency_s" in local:
        LOCAL_RULE_LATENCY = float(local["latency_s"])
    if "power_w" in local:
        P_LOCAL = float(local["power_w"])
    return cal


def code_sha256() -> str:
    """全部 sim/*.py（含 calib/*.py）的内容哈希；只做溯源。"""
    import hashlib
    base = os.path.dirname(os.path.abspath(__file__))
    paths = [os.path.join(base, f) for f in os.listdir(base) if f.endswith(".py")]
    calib = os.path.join(base, "calib")
    if os.path.isdir(calib):
        paths += [os.path.join(calib, f) for f in os.listdir(calib) if f.endswith(".py")]
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(os.path.basename(p).encode("utf-8"))
        h.update(open(p, "rb").read())
    return h.hexdigest()


def core_sha256() -> str:
    """决定 trace/动态/观测/训练语义的核心文件哈希。"""
    import hashlib
    base = os.path.dirname(os.path.abspath(__file__))
    paths = [
        os.path.join(base, "config.py"),
        os.path.join(base, "generator.py"),
        os.path.join(base, "env.py"),
        os.path.join(base, "gym_env.py"),
        os.path.join(base, "obs_view.py"),
        os.path.join(base, "load_view.py"),
        os.path.join(base, "eval_ppo.py"),
        os.path.join(base, "policies.py"),
        os.path.join(base, "metrics.py"),
        os.path.join(base, "train_ppo.py"),
        os.path.join(base, "ukdale_house2_hourly.json"),
        os.path.join(base, "calib", "calib_v11.json"),
    ]
    h = hashlib.sha256()
    for p in sorted(paths):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"core 文件缺失: {p}")
        h.update(os.path.basename(p).encode("utf-8"))
        h.update(open(p, "rb").read())
    return h.hexdigest()


def formal_meta() -> dict:
    """正式实验 metadata 统一字段（写入每个结果目录）。"""
    return {
        "profile": SIM_PROFILE,
        "output_mode": OUTPUT_LENGTH_MODE,
        "deadline_rule": DEADLINE_RULE,
        "deadline_min_factor": DEADLINE_MIN_FACTOR,
        "deadline_range_override": {k: [round(x, 6) for x in v]
                                    for k, v in DEADLINE_RANGE_OVERRIDE.items()},
        "deadline_range_by_local": {f"{k[0]}|{k[1]}": [round(x, 6) for x in v]
                                    for k, v in DEADLINE_RANGE_BY_LOCAL.items()},
        "deadline_floor": {f"{k[0]}|{k[1]}": round(v, 6)
                           for k, v in DEADLINE_FLOOR.items()},
        "calib_path": CALIB_PATH,
        "calib_sha256": CALIB_SHA256,
        "calib_sha256_pin": CALIB_SHA256_PIN,
    }


# 自动加载（import 时不变量）：v10 不加载 calib；v11/v11_oracle 强制加载并校验
# 口径/哈希；CALIB_JSON 缺失或路径错直接报错，避免“标称正式、实际 v10”。
_CALIB_ENV = os.environ.get("CALIB_JSON", "")
_DEFAULT_CALIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib", "calib_v11.json")
if SIM_PROFILE == "v10":
    if _CALIB_ENV:
        raise RuntimeError("SIM_PROFILE=v10 不允许设置 CALIB_JSON")
    _want = ("oracle", "legacy", 1.15)
    _got = (OUTPUT_LENGTH_MODE, DEADLINE_RULE, DEADLINE_MIN_FACTOR)
    if _got != _want:
        raise RuntimeError(f"[v10] 口径 {_got} != 复现口径 {_want}；正式实验请用 SIM_PROFILE=v11")
else:
    _calib_path = _CALIB_ENV or _DEFAULT_CALIB
    if not os.path.isfile(_calib_path):
        raise FileNotFoundError(f"CALIB_JSON 不存在: {_calib_path!r}")
    load_calibration(_calib_path)
    _want = (_PROFILE_MODE[SIM_PROFILE], "calibrated", 1.5)
    _got = (OUTPUT_LENGTH_MODE, DEADLINE_RULE, DEADLINE_MIN_FACTOR)
    if _got != _want:
        raise RuntimeError(f"[{SIM_PROFILE}] 口径 {_got} != 正式口径 {_want}；v10 复现请用 V10_COMPAT=1")
    if CALIB_SHA256 != CALIB_SHA256_PIN:
        raise RuntimeError(f"calib SHA256={CALIB_SHA256} 与预注册 §8.1 登记值不符")
    if abs(LEVELS["L1"]["weight"] - 1.0) > 1e-12:
        raise RuntimeError("正式 profile 要求 L1_PENALTY=1.0（统一 −1）；A2 消融请显式覆盖")
