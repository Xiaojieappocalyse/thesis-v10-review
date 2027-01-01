# -*- coding: utf-8 -*-
"""v10.3-F PolicyContext 字段权限表（D3-4/T6，初版）。

明确所有策略可见字段与隐藏字段；隐藏字段包括真实 output_tokens、真实 cloud_net、
受限视图真实 busy_count、未来状态/任务、其他策略动作。Runner/策略测试据此检查。
"""

POLICY_NAMES = ("DQN", "Greedy", "B3", "EDF", "Static")

TASK_VISIBLE = (
    "task.tid", "task.type_key", "task.arrival", "task.data_bytes",
    "task.input_tokens", "task.output_est", "task.deadline", "task.level",
    "task.local_rule_ok", "task.tf1", "task.tf2", "task.zone",
    "task.cloud_allowed", "task.edge_allowed",
)
POOL_VISIBLE = (
    "pool.layer", "pool.slots", "pool.busy_frac", "pool.pending",
    "pool.min_avail_rel", "pool.load_estimate",
)
STATE_VISIBLE = ("state.t", "state.load_index", "state.grid_load_level",
                 "state.fault_state", "state.state")
HIDDEN_FIELDS = (
    "task.output_tokens", "task.cloud_net", "pool.busy_count_true",
    "pool.busy_list", "pool.pending_future", "future_state", "future_tasks",
    "other_policy_actions", "env.hidden_rng",
)

# 字段权限：同信息集比较组使用同一可见集合；理想信息基线单独标记
FIELD_PERMISSIONS = {
    "DQN": {f: "visible" for f in TASK_VISIBLE + POOL_VISIBLE + STATE_VISIBLE},
    "Greedy": {f: "visible" for f in TASK_VISIBLE + POOL_VISIBLE + STATE_VISIBLE},
    "B3": {f: "visible" for f in TASK_VISIBLE + POOL_VISIBLE + STATE_VISIBLE},
    "EDF": {f: "visible" for f in TASK_VISIBLE + POOL_VISIBLE + STATE_VISIBLE},
    "Static": {f: "visible" for f in TASK_VISIBLE + POOL_VISIBLE + STATE_VISIBLE},
    "ideal_baseline": {f: "baseline_only" for f in HIDDEN_FIELDS},
}
for _p in POLICY_NAMES:
    for _f in HIDDEN_FIELDS:
        FIELD_PERMISSIONS[_p][_f] = "hidden"


class PolicyContext:
    """访问检查器：未声明/隐藏字段访问抛 PermissionError。"""

    def __init__(self, policy_name):
        if policy_name not in POLICY_NAMES:
            raise ValueError(f"unknown policy: {policy_name!r}")
        self.policy_name = policy_name
        self.permissions = FIELD_PERMISSIONS[policy_name]

    def permission(self, field):
        return self.permissions.get(field, "hidden")

    def can_access(self, field, mode="visible"):
        p = self.permission(field)
        if mode == "baseline_only":
            return p in ("visible", "baseline_only")
        return p == "visible"

    def require(self, field, mode="visible"):
        if not self.can_access(field, mode):
            raise PermissionError(f"{self.policy_name} 无权访问字段 {field!r} (permission={self.permission(field)})")
        return True

    def visible_fields(self):
        return tuple(sorted(k for k, v in self.permissions.items() if v == "visible"))


def check_same_information_set(policies):
    """检查给定策略集合是否拥有相同可见字段（同信息集比较）。"""
    sets = {p: set(PolicyContext(p).visible_fields()) for p in policies}
    base = sets[policies[0]]
    for p, s in sets.items():
        if s != base:
            raise AssertionError(f"信息集不一致: {p} 与 {policies[0]} 差异 {s ^ base}")
    return True
