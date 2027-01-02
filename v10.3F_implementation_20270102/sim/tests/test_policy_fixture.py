# -*- coding: utf-8 -*-
"""独立测试夹具：受控构造固定行为桩策略，不向生产模块暴露注册 API。

只允许从 FIXTURE_BEHAVIORS 枚举选择行为；不接受外部 callable，
因此测试夹具无法被用作“自定义 lambda 冒充合法策略”的注册入口。
"""
from dataclasses import replace
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from policy_context import _tag_trusted_impl, resolve_policy_context

FIXTURE_BEHAVIORS = frozenset({
    "force_cloud", "force_edge1", "force_edge2", "force_local",
    "return_none",
    "leak_vars", "leak_dict", "leak_object_getattribute",
    "leak_output_tokens", "leak_deadline", "peek_output_tokens",
})

_FIXTURE_CACHE = {}


def _build_stub(behavior):
    if behavior == "force_cloud":
        return lambda t, e, c: "cloud"
    if behavior == "force_edge1":
        return lambda t, e, c: "edge1"
    if behavior == "force_edge2":
        return lambda t, e, c: "edge2"
    if behavior == "force_local":
        return lambda t, e, c: "local"
    if behavior == "return_none":
        return lambda t, e, c: None
    if behavior == "leak_vars":
        return lambda t, e, c: vars(t)
    if behavior == "leak_dict":
        return lambda t, e, c: t.__dict__
    if behavior == "leak_object_getattribute":
        return lambda t, e, c: object.__getattribute__(t, "_task")
    if behavior == "leak_output_tokens":
        return lambda t, e, c: t.output_tokens
    if behavior == "leak_deadline":
        return lambda t, e, c: t.deadline
    if behavior == "peek_output_tokens":
        return lambda t, e, c: "edge1" if t.output_tokens > 0 else "edge2"
    raise ValueError(f"unknown fixture behavior: {behavior!r}")


def make_fixture_policy(identity, behavior):
    """返回按给定身份登记的固定行为桩；不接受外部 callable。"""
    if behavior not in FIXTURE_BEHAVIORS:
        raise ValueError(f"unsupported fixture behavior: {behavior!r}")
    canon = resolve_policy_context(identity)
    key = (canon, behavior)
    if key in _FIXTURE_CACHE:
        return _FIXTURE_CACHE[key]
    impl = _build_stub(behavior)
    impl.policy_context_name = canon
    _tag_trusted_impl(canon, impl, source="test_fixture")
    _FIXTURE_CACHE[key] = impl
    return impl


def make_state_mutating_fixture(identity, state_model, mode="timeline", *,
                                raise_after=False):
    """受控攻击夹具：策略 callable 内篡改外生 state_model，验证 runner 策略调用边界。

    只接受已构造 RunStateModel 与枚举 mode，不接受外部 callable；
    仍经 _tag_trusted_impl 登记，确保攻击能到达 runner 的纯物理状态边界检查。
    raise_after=True 时在真实篡改后主动抛 RuntimeError，用于覆盖异常退出路径。
    """
    if mode not in ("timeline", "current"):
        raise ValueError(f"unsupported mutation mode: {mode!r}")
    canon = resolve_policy_context(identity)
    key = ("mutate_state_model", canon, mode, bool(raise_after), id(state_model))
    if key in _FIXTURE_CACHE:
        return _FIXTURE_CACHE[key]

    def impl(t, e, c):
        if mode == "timeline":
            s0 = state_model._snaps[0]
            state_model._snaps[0] = replace(s0, load_index=s0.load_index + 0.3)
        else:
            s = state_model._snaps[-1]
            state_model._snaps[-1] = replace(s, fault_state=1, state="abnormal",
                                            grid_load_level=2)
        if raise_after:
            raise RuntimeError("deliberate policy failure after state mutation")
        return "edge1"

    impl.policy_context_name = canon
    _tag_trusted_impl(canon, impl, source="test_fixture")
    _FIXTURE_CACHE[key] = impl
    return impl


def make_raising_fixture(identity, message="deliberate policy failure"):
    """受控异常夹具：策略未篡改任何状态，仅主动抛 RuntimeError。"""
    canon = resolve_policy_context(identity)
    key = ("raise_only", canon, message)
    if key in _FIXTURE_CACHE:
        return _FIXTURE_CACHE[key]

    def impl(t, e, c):
        raise RuntimeError(message)

    impl.policy_context_name = canon
    _tag_trusted_impl(canon, impl, source="test_fixture")
    _FIXTURE_CACHE[key] = impl
    return impl


FUTURE_TASK_PHYSICAL_FIELDS = frozenset({"cloud_net", "deadline", "data_bytes"})


def make_future_task_mutating_fixture(identity, tasks, target_tid, field, value,
                                      *, raise_after=False):
    """受控攻击夹具：策略闭包通过共享任务列表引用修改未来任务的物理字段。

    用于验证 tasks_physical_sha256 必须在每次快照时按真实任务列表重算，
    不能把 runner 启动时的静态哈希当作动态状态证明。
    raise_after=True 时在真实篡改后主动抛 RuntimeError，覆盖异常退出路径。
    """
    if field not in FUTURE_TASK_PHYSICAL_FIELDS:
        raise ValueError(f"unsupported future task physical field: {field!r}")
    canon = resolve_policy_context(identity)
    key = ("mutate_future_task", canon, id(tasks), int(target_tid), field,
           value, bool(raise_after))
    if key in _FIXTURE_CACHE:
        return _FIXTURE_CACHE[key]

    def impl(t, e, c):
        for task in tasks:
            if task.tid == target_tid:
                setattr(task, field, value)
                if raise_after:
                    raise RuntimeError(
                        "deliberate policy failure after future task mutation")
                return "edge1"
        raise RuntimeError(f"target future task {target_tid} not found")

    impl.policy_context_name = canon
    _tag_trusted_impl(canon, impl, source="test_fixture")
    _FIXTURE_CACHE[key] = impl
    return impl
