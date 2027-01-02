# Day4B P0-2 最后一轮补充整改：异常退出路径与任务列表动态物理哈希（开发者侧证据）

日期：2027-01-02
角色：开发者线（修改、运行、提交证据；不自行宣布验收通过）
审查基准：GPT 第二轮复审意见，参考 commit `31566286144f392e590f5b74c9f6a2df08d13201`
门禁：**5,790 仍 NO-GO**，Gate A 未关闭，等待审查线独立复审

---

## 0. 本轮范围

只处理审查线指出的两个边界，不重构 runner，不改变实验定义，不扩大其他模块整改：

1. 策略异常退出时跳过 post-policy 状态检查；
2. `tasks_physical_sha256` 在 runner 启动时计算一次后一直复用旧值。

---

## 1. 问题一：策略异常退出必须同样接受 post-policy 检查

### 修改前

```python
requested = choose_layer(g_task, g_edges, g_cloud)
post_policy_snap = runner_physical_state_snapshot(...)
```

策略在调用期间修改 `state_model` 后抛异常时，控制流直接跳出，`post_policy_snap` 不会执行，外部共享状态被污染却无任何告警。

### 修改后（`sim/scenario_runner_v103f.py::run_policy_v103f`）

抽取出统一判定 `_assert_policy_call_purity(...)`，并用 `try/except BaseException` 包住 `choose_layer()`：

```python
pre_snap = runner_physical_state_snapshot(
    pools, arrivals, t, ai - 1, state_model=state_model,
    scenario=scenario, task=task)
pre_hash = _canonical_json_sha256(pre_snap)
try:
    requested = choose_layer(g_task, g_edges, g_cloud)
except BaseException as exc:
    post_policy_snap = runner_physical_state_snapshot(
        pools, arrivals, t, ai - 1, state_model=state_model,
        scenario=scenario, task=task)
    post_policy_hash = _canonical_json_sha256(post_policy_snap)
    _assert_policy_call_purity(
        pre_snap, pre_hash, post_policy_snap, post_policy_hash,
        policy_name, task, scenario, cause=exc)
    raise  # 未篡改时原样传播原始策略异常，不误报为状态篡改
post_policy_snap = runner_physical_state_snapshot(...)
post_policy_hash = _canonical_json_sha256(post_policy_snap)
_assert_policy_call_purity(
    pre_snap, pre_hash, post_policy_snap, post_policy_hash,
    policy_name, task, scenario)
```

判定逻辑（对正常返回与异常退出完全同源）：

```python
if pre_hash != post_policy_hash or pre_snap != post_policy_snap:
    msg = (f"policy mutated physical environment: policy={policy_name!r}, "
           f"task_id={task.tid}, stage=policy_call, scenario={scenario}, "
           f"pre_state_hash={pre_hash[:16]}, "
           f"post_policy_state_hash={post_policy_hash[:16]}")
    if cause is not None:
        msg += f", policy_exception={type(cause).__name__}: {cause}"
    raise AssertionError(msg) from cause
```

- 篡改 + 异常退出：抛 `AssertionError`，含策略身份、`task_id`、`stage=policy_call` 与两侧哈希；原始异常写入异常链 `__cause__` 及错误文本 `policy_exception=`；不执行动作、不记录事件。
- 未篡改 + 异常退出：`raise` 原样重抛原始异常，不把普通策略错误误判为状态篡改。
- 检查不依赖 `collect_events`，在所有运行路径上强制执行。

---

## 2. 问题二：任务列表物理字段属于策略纯度保护范围

### 设计判定

**任务列表（含尚未处理任务）的物理字段属于策略纯度保护范围**，理由：`deadline`、`cloud_net`、`data_bytes`、`arrival` 等字段直接决定后续 `final_mask`、合法动作集、调度耗时与奖励，修改未来任务物理字段等价于篡改物理环境，而非策略的正常决策输出。因此不能用"正常策略只收到 GuardedTask"作为放弃覆盖的依据，而应让每次快照反映真实任务列表状态。

### 修改后

`runner_physical_state_snapshot(pools, arrivals, ...)` 不再接收启动时算好的静态哈希字符串，而是每次调用现场执行 `tasks_physical_hash(arrivals)`：

```python
snap = {
    "tasks_physical_sha256": tasks_physical_hash(arrivals),
    ...
}
```

`run_policy_v103f` 中删除 `tasks_physical = tasks_physical_hash(arrivals)`，所有采样点（pre-policy、异常路径 post-policy、正常路径 post-policy、post-action）直接传实时 `arrivals` 列表。`runner_physical_state_hash` 同步改signature。启动时静态哈希不再作为任何一次快照的动态状态证明。

### 安全边界声明

- 覆盖：策略通过共享任务列表引用、闭包、全局可见对象在 `choose_layer()` 执行期间修改任意已处理/未处理任务的物理字段（含 `cloud_net`、`deadline`、`data_bytes` 等），在当前策略调用结束时即被 `pre != post_policy` 检出，并阻断动作与事件记录。
- 不覆盖（已声明的 P1 / 非沙箱边界）：同进程恶意代码在策略调用内部完成"修改 + 在返回前恢复"、或直接改写 Python 私有结构/函数 `__code__`、或绕过受控注册表，仍需进程隔离才能对抗；本轮不宣称恶意代码沙箱。

---

## 3. 三项新增真实负向测试

测试文件：`sim/tests/test_day4b_policy_state_boundary.py`
受控夹具扩展：`sim/tests/test_policy_fixture.py`（仍只经私有 `_tag_trusted_impl` 登记，不接受外部 callable）

| 测试 | 攻击与断言 |
| --- | --- |
| C `test_exception_exit_after_state_mutation_is_detected_and_chained` | `make_state_mutating_fixture(..., raise_after=True)` 真实修改 `state_model._snaps[0].load_index` 后抛 `RuntimeError`；断言捕获 `AssertionError`（含 `policy='Greedy'`、`task_id=0`、`stage=policy_call`、原始异常文本），`__cause__` 为原 `RuntimeError`，`_event_record`/`_Pool.offer` 调用数均为 0，且 `state_hash(sm)` 确实改变 |
| D `test_exception_exit_without_mutation_propagates_original_exception` | `make_raising_fixture` 仅抛 `RuntimeError("clean policy failure")`；断言原始异常原样传播、`__cause__` 为 None、`state_hash` 未变、无动作无事件 |
| E `test_future_task_physical_mutation_via_shared_closure_is_detected` | `make_future_task_mutating_fixture` 通过共享 `tasks` 闭包把未来任务 `tid=1` 的 `deadline` 加 100；断言当前 `task_id=0` 的策略调用即抛 `AssertionError`，spy 捕获的两次快照满足 `tasks_physical_sha256` 不同而 `task_physical_sha256` 相同（证明差异来自未来任务而非当前任务），`_event_record`/`_Pool.offer` 调用数均为 0 |

实际输出（`evidence/Day4B_P0_2_final_boundary_tests.log`）：

```text
Ran 5 tests in 0.025s
OK
```

（本文件含原 A/B 两项 + 本轮新增 C/D/E 三项。）

全量测试：`C:\Python314\python.exe -m unittest discover -s tests -p "test_*.py"` → **Ran 101 tests in 35.487s — OK**（原 98 + 本轮 3）。

---

## 4. 修改文件清单

| 文件 | 改动 |
| --- | --- |
| `sim/scenario_runner_v103f.py` | 新增 `_assert_policy_call_purity`；`run_policy_v103f` 用 `try/except BaseException` 覆盖异常退出路径；`runner_physical_state_snapshot`/`runner_physical_state_hash` 改为每次快照动态重算 `tasks_physical_hash(arrivals)` |
| `sim/tests/test_policy_fixture.py` | `make_state_mutating_fixture` 增加 `raise_after`；新增 `make_raising_fixture`、`make_future_task_mutating_fixture` |
| `sim/tests/test_day4b_policy_state_boundary.py` | 新增 C/D/E 三项真实负向测试 |
| `evidence/Day4B_P0_2_FinalBoundaryFix.md` | 本报告 |
| `evidence/Day4B_P0_2_final_boundary_tests.log` | 五项针对性测试实际输出 |
| `SOURCE_MANIFEST_sha256.txt` | 刷新并逐条校验 GitHub blob 0 mismatch |

提交 SHA：以 GitHub `main` 实际 HEAD 为准（本报告不自引用伪造 SHA）。

---

## 5. 门禁与限制

- 本轮仅补齐 P0-2 的两项复审边界，不自行宣布 P0-2 关闭、不自行宣布 Gate A 通过；
- 原有非沙箱限制与 P1 项不变；
- **5,790 继续 NO-GO**，等待审查线以 GitHub 实际提交为准独立复审。
