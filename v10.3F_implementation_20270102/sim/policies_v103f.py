# -*- coding: utf-8 -*-
"""v10.3-F 规则策略（D3-2）：所有选择限定在 final_mask 合法层内。"""
import random

import config as C
from policies import _ept, nearest_edge
from business_mask import final_mask, legal_actions
from obs_v103f import scenario_obs_state
from rng_keyed import keyed_uniform
from policy_context import _tag_trusted_impl, require_guarded

LAYERS = ("local", "edge1", "edge2", "cloud")


def legal_layers(task, scenario, state_model=None, edges=None, cloud=None):
    if edges is not None and cloud is not None:
        require_guarded(task, edges, cloud)
    state = scenario_obs_state(scenario, state_model, task.arrival)
    mask = final_mask(task, scenario=scenario, state=state)
    return [LAYERS[i] for i in legal_actions(mask)], mask, state


def _loads(edges, cloud):
    return ([p.load_estimate() for p in edges], cloud.load_estimate())


def _pick_first_legal(preference, legal):
    for layer in preference:
        if layer in legal:
            return layer
    return legal[0] if legal else None


def make_policies_v103f(seed=0, scenario="E4", state_model=None):
    rng = random.Random(seed + 12345)

    def greedy(task, edges, cloud):
        require_guarded(task, edges, cloud)
        legal, _m, _s = legal_layers(task, scenario, state_model, edges, cloud)
        if not legal:
            return None
        e, c = _loads(edges, cloud)
        return min(legal, key=lambda L: _ept(task, L, e, c))

    def static(task, edges, cloud):
        require_guarded(task, edges, cloud)
        legal, _m, _s = legal_layers(task, scenario, state_model, edges, cloud)
        if not legal:
            return None
        pref = ("local",) if task.local_rule_ok else (("cloud",) if task.type_key == "qa" else (nearest_edge(task),))
        preference = list(pref) + [x for x in ("local", nearest_edge(task), "cloud", "edge2", "edge1") if x not in pref]
        return _pick_first_legal(preference, legal)

    def nearest(task, edges, cloud):
        require_guarded(task, edges, cloud)
        legal, _m, _s = legal_layers(task, scenario, state_model, edges, cloud)
        if not legal:
            return None
        pref = ("local", nearest_edge(task)) if task.local_rule_ok else (nearest_edge(task),)
        preference = list(pref) + [x for x in ("edge2", "edge1", "local", "cloud") if x not in pref]
        return _pick_first_legal(preference, legal)

    def _tag(fn, ctx_name):
        fn.policy_context_name = ctx_name
        _tag_trusted_impl(ctx_name, fn, source="factory")
        return fn

    return {
        "static_rule": _tag(static, "Static"),
        "nearest_feasible": _tag(nearest, "EDF"),
        "edf": _tag(nearest, "EDF"),
        "greedy_ept": _tag(greedy, "Greedy"),
        "feasible_greedy": _tag(greedy, "Greedy"),
    }


class B3Policy:
    """B3 六变体（v10.3-F）：主变体 B3-2(eps=.02)/B3-4(theta>=2)。

    epsilon/theta 仅当基础 greedy 原选 cloud 时触发；edge2 不可行→合法非云 EPT 最小→
    无则 cloud + forced_fallback（返回原 cloud；runner 可依据 last_event 记录）。
    """
    policy_context_name = "B3"

    def __init__(self, variant, scenario, state_model, base_policy, seed):
        self.variant = variant
        self.scenario = scenario
        self.state_model = state_model
        self.base = base_policy
        self.seed = int(seed)
        self.last_event = {}

    def __call__(self, task, edges, cloud):
        require_guarded(task, edges, cloud)
        base_layer = self.base(task, edges, cloud)
        legal, mask, state = legal_layers(task, self.scenario, self.state_model, edges, cloud)
        event = {"requested": base_layer, "executed": base_layer, "forced_fallback": False,
                 "b3_intervened": False, "b3_variant": f"B3-{self.variant}"}
        if base_layer is None:
            event["executed"] = None
            self.last_event = event
            return None

        e, c = _loads(edges, cloud)
        force = False
        if self.variant in (1, 2, 3):
            eps = {1: 0.01, 2: 0.02, 3: 0.05}[self.variant]
            # keyed RNG：同 (seed, event, task_id) 在 E4/E4-neutral 及不同调用顺序下取同一 U
            u = keyed_uniform(self.seed, "b3_epsilon", task.tid, 0)
            if base_layer == "cloud" and u < eps:
                force = True
        elif self.variant in (4, 5):
            theta = {4: 2, 5: 4}[self.variant]
            if base_layer == "cloud" and c >= theta:
                force = True
        elif self.variant == 6:
            theta = 4
            if base_layer == "cloud" and c >= theta:
                # 只在合法 local/edge1 中按 EPT 最小；无则回退 feasible-greedy
                cand = [L for L in ("local", "edge1") if L in legal]
                chosen = min(cand, key=lambda L: _ept(task, L, e, c)) if cand else base_layer
                event.update(executed=chosen, b3_intervened=(chosen != base_layer))
                self.last_event = event
                return chosen

        if force:
            if "edge2" in legal:
                chosen = "edge2"
            else:
                non_cloud = [L for L in legal if L != "cloud"]
                if non_cloud:
                    chosen = min(non_cloud, key=lambda L: _ept(task, L, e, c))
                elif "cloud" in legal:
                    chosen = "cloud"
                    event["forced_fallback"] = True
                else:
                    chosen = None
            event.update(executed=chosen, b3_intervened=(chosen != base_layer))
            self.last_event = event
            return chosen
        self.last_event = event
        return base_layer


def make_b3_policies_v103f(seed=0, scenario="E4", state_model=None):
    bases = make_policies_v103f(seed=seed, scenario=scenario, state_model=state_model)
    base = bases["greedy_ept"]
    out = {}
    for v in range(1, 7):
        impl = B3Policy(v, scenario, state_model, base, seed)
        _tag_trusted_impl("B3", impl, source="factory")
        out[f"B3-{v}"] = impl
    return out
