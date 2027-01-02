# -*- coding: utf-8 -*-
"""v10.3-F PolicyContext / 不可变决策快照（Day 4-B B1-B3）。

设计：
- 策略拿到的是从原始 task/pool 提取的不可变快照（dataclass frozen+slots），
  快照中不包含原始 task/pool 引用、不包含 output_tokens/cloud_net/真实 busy_count；
- 因此 `__dict__` / `vars()` / `object.__getattribute__` 不能取出原始对象；
- 同一 Python 进程内这不是恶意代码安全沙箱；它约束的是受支持的 runner 执行模型下
  的策略信息接口（如需对抗任意恶意策略，应使用进程隔离）。
"""
from dataclasses import dataclass
from types import MappingProxyType
from typing import Tuple

import numpy as np  # noqa: F401 (kept for callers expecting numeric helpers)

# 私有注册令牌与受控调用模块白名单：
# 只有本模块内部持有 token，且只有受控生产工厂 / 独立测试夹具模块能调用打标入口；
# 调用方不能仅靠设置 callable.policy_context_name 或调用公开注册函数伪装身份。
_REGISTRY_TOKEN = object()
_TRUSTED_IMPL_MARKER = object()
_TRUSTED_CALLER_MODULES = frozenset({
    "policies_v103f", "eval_v103f", "test_policy_fixture",
})

POLICY_NAMES = ("DQN", "Greedy", "B3", "EDF", "Static", "PPO")
HIDDEN_TASK_ATTRS = ("output_tokens", "cloud_net")

# 可见字段（当前五类比较策略同一可见集；PolicyContext 仍按身份绑定）
TASK_FIELDS = (
    "tid", "type_key", "arrival", "data_bytes", "input_tokens",
    "output_est", "deadline", "level", "local_rule_ok",
    "tf1", "tf2", "zone", "cloud_allowed", "edge_allowed",
)
POOL_FIELDS = (
    "layer", "slots", "busy_frac", "pending", "min_avail_rel", "load_estimate",
)
STATE_FIELDS = ("t", "load_index", "grid_load_level", "fault_state", "state")

POLICY_CONTEXT_ALIASES = MappingProxyType({
    "Static": "Static", "static": "Static", "static_rule": "Static",
    "EDF": "EDF", "edf": "EDF", "nearest_feasible": "EDF",
    "Greedy": "Greedy", "greedy": "Greedy", "greedy_ept": "Greedy",
    "greedy_energy": "Greedy", "feasible_greedy": "Greedy",
    "rule": "Greedy",
    "B3": "B3", **{f"B3-{i}": "B3" for i in range(1, 7)}, "b3": "B3",
    "PPO": "PPO", "ppo": "PPO", "ppo_test": "PPO",
    "DQN": "DQN", "dqn": "DQN",
})


def resolve_policy_context(policy_name):
    """策略身份白名单；未注册身份直接拒绝。"""
    if not isinstance(policy_name, str) or policy_name not in POLICY_CONTEXT_ALIASES:
        raise ValueError(f"unregistered policy identity: {policy_name!r}")
    return POLICY_CONTEXT_ALIASES[policy_name]


@dataclass(frozen=True, slots=True)
class _TrustedEntry:
    identity: str
    tag: object
    impl: object
    impl_type: str
    source: str


class TrustedPolicyRegistry:
    """可信策略实现注册表：身份 ↔ 具体 callable 对象双向绑定。

    - 仅持有私有 token 的本模块注册入口可写入；
    - 按 callable 对象身份（id + `is`）与标签快照双重校验，
      使“自定义 callable 伪造 policy_context_name”和“替换/篡改已注册对象”均失败；
    - 同进程内若恶意代码直接改写私有字典或源码，不属于本信息接口隔离模型
      （需要进程隔离），故不宣称恶意代码沙箱。
    """

    def __init__(self):
        self._entries = {}
        self._frozen = False

    def register(self, identity, impl, *, source, token):
        if token is not _REGISTRY_TOKEN:
            raise PermissionError("禁止绕过工厂/测试夹具注册可信策略")
        if self._frozen:
            raise PermissionError("可信策略注册表已冻结，禁止新增或替换实现")
        if not callable(impl):
            raise TypeError("策略实现必须可调用")
        if getattr(impl, "_trusted_impl_marker", None) is not _TRUSTED_IMPL_MARKER:
            raise PermissionError("策略实现未由受控工厂打标，禁止登记")
        canon = resolve_policy_context(identity)
        tag = getattr(impl, "policy_context_name", None)
        if tag is not None and tag != canon:
            raise ValueError(f"策略标签 {tag!r} 与注册身份 {canon!r} 不一致")
        key = id(impl)
        existing = self._entries.get(key)
        if existing is not None:
            if existing.impl is not impl or existing.identity != canon or existing.tag != tag:
                raise ValueError("禁止替换已注册策略实现")
            return existing
        entry = _TrustedEntry(canon, tag, impl, type(impl).__qualname__, source)
        self._entries[key] = entry
        return entry

    def verify(self, identity, impl):
        """校验 callable 是否已按该身份登记且未被替换/改标签；返回规范身份。"""
        canon = resolve_policy_context(identity)
        entry = self._entries.get(id(impl))
        if entry is None or entry.impl is not impl:
            raise ValueError(f"未登记的策略实现，禁止以 {canon!r} 身份执行")
        if getattr(impl, "_trusted_impl_marker", None) is not _TRUSTED_IMPL_MARKER:
            raise PermissionError("策略实现缺少受控工厂标记，禁止执行")
        if entry.identity != canon:
            raise ValueError(
                f"策略身份不匹配：实现登记为 {entry.identity!r}，调用声明 {canon!r}")
        current_tag = getattr(impl, "policy_context_name", None)
        if current_tag != entry.tag:
            raise ValueError(
                f"已登记策略标签被篡改：登记 {entry.tag!r}，当前 {current_tag!r}")
        return canon

    def entries_snapshot(self):
        """仅供审计/证据：返回 (身份, 来源, 标签, 实现类型) 不可变快照。"""
        return tuple(sorted(
            (e.identity, e.source, str(e.tag), e.impl_type)
            for e in self._entries.values()))

    def freeze(self):
        self._frozen = True

    def is_frozen(self):
        return self._frozen


TRUSTED_POLICIES = TrustedPolicyRegistry()


def _tag_trusted_impl(identity, impl, *, source):
    """受控内部入口：校验调用模块白名单后打标并登记可信策略实现。

    - 不接受外部传入 token，也不存在替调用方自动提供 token 的公开函数；
    - 调用方模块必须在 _TRUSTED_CALLER_MODULES 中（生产工厂或独立测试夹具）；
    - 同进程直接伪造模块名/改写私有结构不属本信息接口隔离模型（非沙箱）。
    """
    import sys
    caller = sys._getframe(1).f_globals.get("__name__")
    if caller not in _TRUSTED_CALLER_MODULES:
        raise PermissionError(f"禁止非受控模块登记可信策略: {caller!r}")
    if TRUSTED_POLICIES.is_frozen():
        raise PermissionError("可信策略注册表已冻结，禁止新增或替换实现")
    try:
        object.__setattr__(impl, "_trusted_impl_marker", _TRUSTED_IMPL_MARKER)
    except (AttributeError, TypeError) as exc:
        raise TypeError(f"策略实现不支持可信标记: {exc}")
    return TRUSTED_POLICIES.register(
        identity, impl, source=source, token=_REGISTRY_TOKEN)


def freeze_trusted_policies():
    """生产/测试显式冻结注册表；冻结后任何新实现登记均被拒绝。"""
    TRUSTED_POLICIES.freeze()
    return True


@dataclass(frozen=True, slots=True)
class GuardedTask:
    tid: int
    type_key: str
    arrival: float
    data_bytes: int
    input_tokens: int
    output_est: float
    deadline: float
    level: str
    local_rule_ok: bool
    tf1: float
    tf2: float
    zone: str
    cloud_allowed: bool
    edge_allowed: Tuple[bool, bool]

    def __getattr__(self, name):
        if name in HIDDEN_TASK_ATTRS or name.startswith("_"):
            raise PermissionError(f"禁止访问任务隐藏字段/内部引用: {name!r}")
        raise AttributeError(name)


@dataclass(frozen=True, slots=True)
class GuardedPool:
    layer: str
    slots: int
    busy_frac: float
    pending: float
    min_avail_rel: float
    load_est: float

    def __getattr__(self, name):
        if name.startswith("_") or name in ("busy_count", "busy_n", "busy", "pending_list"):
            raise PermissionError(f"禁止访问池隐藏字段/内部引用: {name!r}")
        raise AttributeError(name)

    def pending_n(self):
        return self.pending

    def load_estimate(self):
        return self.load_est

    def feat(self, now=0.0):
        from obs_view import PoolFeat
        return PoolFeat(self.busy_frac, self.pending, self.min_avail_rel)


@dataclass(frozen=True, slots=True)
class DecisionContext:
    policy_name: str
    task: GuardedTask
    edges: Tuple[GuardedPool, ...]
    cloud: GuardedPool


def _task_snapshot(task) -> GuardedTask:
    return GuardedTask(
        tid=int(task.tid), type_key=str(task.type_key), arrival=float(task.arrival),
        data_bytes=int(task.data_bytes), input_tokens=int(task.input_tokens),
        output_est=float(task.output_est), deadline=float(task.deadline),
        level=str(task.level), local_rule_ok=bool(task.local_rule_ok),
        tf1=float(task.tf1), tf2=float(task.tf2), zone=str(task.zone),
        cloud_allowed=(None if task.cloud_allowed is None else bool(task.cloud_allowed)),
        edge_allowed=tuple(bool(x) for x in task.edge_allowed),
    )


def _pool_snapshot(pool, now: float) -> GuardedPool:
    f = pool.feat(now)
    busy_frac = float(f.busy_frac)
    pending = float(f.pending)
    min_rel = float(f.min_avail_rel)
    return GuardedPool(
        layer=str(pool.layer), slots=int(pool.slots), busy_frac=busy_frac,
        pending=pending, min_avail_rel=min_rel,
        load_est=float(pool.load_estimate()),
    )


# 权限表保持用于审计/文档；实际隔离由不可变快照承担
FIELD_PERMISSIONS = {
    p: {**{f"task.{x}": "visible" for x in TASK_FIELDS},
        **{f"pool.{x}": "visible" for x in POOL_FIELDS},
        **{f"state.{x}": "visible" for x in STATE_FIELDS}}
    for p in POLICY_NAMES
}
for _p in POLICY_NAMES:
    for _f in HIDDEN_TASK_ATTRS + ("pool.busy_count_true", "pool.busy_list",
                                   "pool.pending_future", "future_state", "future_tasks",
                                   "other_policy_actions", "env.hidden_rng"):
        FIELD_PERMISSIONS[_p][_f] = "hidden"


class PolicyContext:
    def __init__(self, policy_name):
        self.policy_name = resolve_policy_context(policy_name)
        self.permissions = FIELD_PERMISSIONS[self.policy_name]

    def permission(self, field):
        return self.permissions.get(field, "hidden")

    def can_access(self, field, mode="visible"):
        p = self.permission(field)
        return p == "visible" or (mode == "baseline_only" and p == "baseline_only")

    def require(self, field, mode="visible"):
        if not self.can_access(field, mode):
            raise PermissionError(f"{self.policy_name} 无权访问字段 {field!r}")
        return True

    def visible_fields(self):
        return tuple(sorted(k for k, v in self.permissions.items() if v == "visible"))


def guard_decision(policy_name, task, edges, cloud, now=None):
    """构造不可变决策快照；不保存原始 task/pool 引用。"""
    ctx_name = resolve_policy_context(policy_name)
    if now is None:
        now = float(task.arrival)
    t_snap = _task_snapshot(task)
    e_snaps = tuple(_pool_snapshot(p, now) for p in edges)
    c_snap = _pool_snapshot(cloud, now)
    return t_snap, list(e_snaps), c_snap


def require_guarded(task, edges, cloud):
    if not isinstance(task, GuardedTask):
        raise TypeError("策略必须通过 guarded runner 调用（禁止裸调原始 task）")
    if not all(isinstance(p, GuardedPool) for p in list(edges) + [cloud]):
        raise TypeError("策略必须通过 guarded runner 调用（禁止裸调原始 pool）")
    return True


def check_same_information_set(policies):
    sets = {}
    for p in policies:
        ctx = PolicyContext(p)
        sets[ctx.policy_name] = set(ctx.visible_fields())
    names = list(sets)
    base = sets[names[0]]
    for p, s in sets.items():
        if s != base:
            raise AssertionError(f"信息集不一致: {p} 与 {names[0]} 差异 {s ^ base}")
    return True
