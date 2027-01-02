# -*- coding: utf-8 -*-
"""独立测试夹具：受控构造固定行为桩策略，不向生产模块暴露注册 API。

只允许从 FIXTURE_BEHAVIORS 枚举选择行为；不接受外部 callable，
因此测试夹具无法被用作“自定义 lambda 冒充合法策略”的注册入口。
"""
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
