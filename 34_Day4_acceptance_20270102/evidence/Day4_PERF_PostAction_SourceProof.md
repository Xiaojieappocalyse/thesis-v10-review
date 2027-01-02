# Day4-PERF：post-action 任务物理哈希复用暂缓批准的源码证据

- 基准：`32f73179b1a08b7b3230c6ef0890d981b7864537` → 本轮实施版本（仅 A/B）
- 结论：**动作执行路径经源码逐条核对，确实不修改任何 Task 物理字段；但按审查线指令不实施 post-action 哈希复用**，阶段 5 仍独立调用 `runner_physical_state_snapshot(..., task_ledger=task_ledger)` 做逐字段比对。本文件与不变量测试 `TestIndependentComparisonAndPostActionInvariant.test_action_execution_does_not_mutate_task_physical_fields` 一并提交，供审查线决定是否放行 C。

## 1. 审查线要求的四项证明

### (1) runner 的动作执行不会改变 Task 物理字段
`sim/scenario_runner_v103f.py` 阶段 5 之前的动作分支（行 648–654）：
- `executed == "local"`：仅执行 `local_out.append((task, "local", task.arrival, task.arrival + C.LOCAL_RULE_LATENCY))`，新建元组、只读 `task`；
- `edge1`/`edge2`/`cloud`：仅调用 `edges[0].offer(task, t, queue_order)` / `edges[1].offer(...)` / `cloud.offer(...)`；
- `unserved` 分支直接 `continue`，不执行动作；
- 回退与非法动作处理（行 617–631）只修改 `forced_fallback`、`rejection_reason`、`executed` 等局部变量，不写 `task`。

### (2) pool 操作不会间接改变 Task 物理字段
`sim/env.py`：
- `_Pool.offer`（行 175–180）：`busy_count() < slots` 时 `_start`，否则 `self.pending.append(task)` + `_sort(order)`；
- `_Pool._start`（行 169–173）：只读 `task.tid`、`service_time(task, ...)`（只读 `data_bytes`/`tf1`/`tf2`/`input_tokens`/`output_tokens`/`type_key`/`cloud_net`），写 `self.busy` 堆与 `self.out.append(...)`；
- `_Pool._sort`（行 182–186）：`self.pending.sort(key=...)` 仅重排 pool 的 pending 列表，只读 `deadline`/`arrival`/`tid`；
- `_Pool.dispatch`（行 188–191）：`self.pending.pop(0)` + `_start`；
- `_Pool.drain`（行 165–167）：只 `heapq.heappop(self.busy)`；
- `AppendOnlyOut.append`（行 77–91）：只读 `task.tid`，写自有 records/rows/hasher；
- `_Pool.busy_time`（行 193–194）：只读 `self.out`。

全路径没有任何 `setattr(task, ...)` 或 `task.<physical_field> = ...`。

### (3) state_model 更新不会影响任务物理字段
- `state_model` 在 `run_policy_v103f` 中仅由 `scenario_obs_state(scenario, state_model, task.arrival)`（行 525）与 `state_hash(state_model)`（快照）读取；`obs_v103f.scenario_obs_state` 行 139–145 仅调用 `state_model.at(t)` 返回 `StateSnapshot`，不接触 `Task` 对象。
- `generator.generate()` 在 runner 之前完成；runner 内不再调用生成器或改写 `state_model`。

### (4) 事件构造不会持有可修改的任务物理引用
- `_event_record`（行 506–538）对 `task` 只读取 `task.tid` 与 `getattr(task, "arrival", None)`，返回纯标量/列表字典；
- 快照通过 `runner_physical_state_snapshot` 生成，`tasks_physical_sha256`、`task_physical_sha256`、`state_model_sha256`、`out_sha256` 均为字符串摘要，`busy`/`pending` 只放 `int(tid)`，`pools` 不含 `Task` 对象引用；
- `AppendOnlyOut.__records` 保留 `(task, layer, s, e)` 元组供最终 `out` 返回值使用，但该元组不可索引赋值，且不在事件快照中暴露。

## 2. 不变量测试
`sim/tests/test_day4b_perf_ledger.py::TestIndependentComparisonAndPostActionInvariant::test_action_execution_does_not_mutate_task_physical_fields`：
- 使用受控 `force_cloud` 策略跑完整 runner，spy 捕获每事件 3 次快照；
- 断言 `post_policy_state.tasks_physical_sha256 == post_action_state.tasks_physical_sha256`；
- 独立断言全部 `Task` 的 13 个物理字段键与运行起点 `_tasks()` 完全一致；
- 断言 `pools.*.out_count` 增长（证明动作确实执行且 out 账本更新，而非空跑）。

## 3. 当前状态
C 未实施：阶段 5 仍执行完整 `runner_physical_state_snapshot(..., task_ledger=task_ledger)` 采样与 `_canonical_json_sha256` 计算，纯度检查覆盖未降低。是否复用 `tasks_physical_sha256` 待审查线单独裁定。
