# Day4B P0-2 follow-up：策略调用前状态采样边界修复（开发者侧证据）

日期：2027-01-02
角色：开发者线（修改、运行、提交证据；不自行宣布验收通过）
门禁：**5,790 仍 NO-GO**，Gate A 未关闭
审查基准：审查线给出的「P0-2 最小边界修复方案」，只修 `run_policy_v103f()` 的事件状态采样时序与审计边界，不重构仿真器、不改变实验定义、不扩大策略体系。

---

## 1. 修改前后的调用顺序

### 修改前（问题）

```python
g_task, g_edges, g_cloud = guard_decision(...)
requested = choose_layer(g_task, g_edges, g_cloud)   # 先调用策略
...
pre_snap = runner_physical_state_snapshot(...)       # 策略之后才采样
```

`pre_state_snapshot` 语义模糊（实际是策略返回后状态），因此无法证明策略 callable 在调用期间没有改变物理环境，也无法区分"策略调用阶段"与"动作执行阶段"的状态变化。

### 修改后（`sim/scenario_runner_v103f.py::run_policy_v103f`）

```python
g_task, g_edges, g_cloud = guard_decision(...)
# 1. 策略 callable 调用前采集完整物理状态（detached 副本）
pre_snap = runner_physical_state_snapshot(...)
pre_hash = _canonical_json_sha256(pre_snap)
# 2. 执行策略
requested = choose_layer(g_task, g_edges, g_cloud)
# 3. 策略返回后、动作执行前再次采集
post_policy_snap = runner_physical_state_snapshot(...)
post_policy_hash = _canonical_json_sha256(post_policy_snap)
# 4. 强制策略调用纯物理状态边界
if pre_hash != post_policy_hash or pre_snap != post_policy_snap:
    raise AssertionError(
        f"policy mutated physical environment: policy={policy_name!r}, "
        f"task_id={task.tid}, stage=policy_call, scenario={scenario}, "
        f"pre_state_hash=..., post_policy_state_hash=...")
# 5. 合法性判断 → 执行动作 → 采集 post_state_snapshot / post_state_hash
```

边界检查在**所有运行路径**上强制执行（不依赖 `collect_events`），并在动作与事件记录之前触发；不一致时立即抛出 `AssertionError`，错误信息含策略身份、task_id、阶段 `policy_call` 与两侧哈希前缀，不执行本次任务动作，不产生任何正常完成事件。

### 快照 detached 性

`runner_physical_state_snapshot()` 与 `physical_state_snapshot()` 返回前均经 `_detached_snapshot()`（纯 JSON 序列化再反序列化），保证返回对象仅含 `dict/list/str/int/float/bool/None`，不持有 `RunStateModel._snaps`、`StateSnapshot`、`_Pool` 或任何内部可变容器引用。策略随后修改原对象不会反向影响已采集的 pre-policy 快照，避免 pre/post 一起看到修改后内容而使审计失效。

外生状态模型覆盖范围不变：`state_model_sha256`（完整时间线摘要）与 `state_model_current`（当前步 load_index/grid_load_level/fault_state/state），外加 `tasks_physical_sha256`、`task_physical_sha256`、时间/到达索引与三个池的 `slots/busy/pending/out`。

---

## 2. 新事件字段定义（`_event_record`）

| 字段 | 准确定义 |
| --- | --- |
| `pre_state_snapshot` / `pre_state_hash` | 策略 callable 执行前的完整物理状态及其 SHA256 |
| `post_policy_state_snapshot` / `post_policy_state_hash` | 策略返回后、动作执行前的完整物理状态及其 SHA256 |
| `post_state_snapshot` / `post_state_hash` | 动作执行后的完整物理状态及其 SHA256；`unserved` 事件等于 pre-policy |
| `environment_state_hash` | 恒等于 `pre_state_hash` |

---

## 3. 路径审计规则更新（`policy_path_audit`）

1. 首次业务 mask 差异之前，两臂每个事件的 pre-policy 状态必须一致；
2. 每臂每个事件 `environment_state_hash == pre_state_hash`，且 `pre-policy == post-policy`（快照与哈希均比对）；首次差异前两臂 post-policy 也必须一致；
3. 首次业务 mask 差异前，两臂 post-action 物理状态也必须一致；
4. 首次差异后，仅当两臂 `executed_action` 相同时比较对应 post-action 状态；比较前先检查两臂 policy 阶段状态是否已分歧，若已分歧则立即抛出 `AssertionError("post-action comparison attempted after pre-action physical state already diverged")`，不把"执行相同动作"直接等价于"环境状态必然相同"；
5. `physical_mask` XOR 必须为零（独立检查项 `physical_mask_xor_zero`）；
6. `mask` 差异必须完全落在 `business_mask` XOR 允许范围内。

新增 summary 字段：`physical_mask_xor_zero`、`policy_purity_ok`、`post_action_hash_ok`；保留 `pre_post_hash_prefix_equal`、`hash_checked_events` 等既有字段。

---

## 4. 两项针对性测试的实际输出

测试文件：`sim/tests/test_day4b_policy_state_boundary.py`；攻击夹具扩展：`sim/tests/test_policy_fixture.py::make_state_mutating_fixture`（仅接受枚举 mutation mode 与已构造 RunStateModel，不接受外部 callable，保持 P0-1 身份绑定边界）。

- **测试 A**：策略 callable 内分别篡改 `state_model` 时间线（`load_index + 0.3`）与当前步状态（`fault_state/state/grid_load_level`）。断言 runner 抛 `AssertionError`（含策略身份 `Greedy`、`task_id=0`、`stage=policy_call`），`_event_record` 调用次数为 0、`_Pool.offer` 调用次数为 0，且 state_model 哈希确实被策略改动（证明攻击真实触达边界）。
- **测试 B**：正常 `greedy_ept` 策略，用 spy 记录 runner 在真实路径上的每一次快照采集，逐事件核对三次采集顺序与 `pre` / `post_policy` / `post_state` 三组字段及哈希一一对应，断言快照为纯 JSON detached 副本、`environment_state_hash == pre_state_hash`、`pre == post_policy`；不强制 `post_state != pre`；并执行真实 `policy_path_audit`。

实际输出（`evidence/Day4B_P0_2_boundary_tests.log`）：

```text
test_mutating_state_model_during_policy_call_is_blocked_before_action ... ok
test_normal_greedy_three_stage_boundaries_and_hash_consistency ... ok
----------------------------------------------------------------------
Ran 2 tests in 0.014s

OK
```

全量测试：`C:\Python314\python.exe -m unittest discover -s tests -p "test_*.py"` → **Ran 98 tests in 18.444s — OK**（原 96 + 本轮 2）。

---

## 5. 真实策略路径审计结果

对 6 类真实策略（static_rule、edf、greedy_ept、B3-2、PPO、DQN）在 E4 / E4-neutral 配对任务上执行 `policy_path_audit`，完整 JSON 见 `evidence/Day4B_P0_2_path_audit_result.json`。摘要：

| 策略 | first_mask_diff_index | prefix_events_checked | hash_checked_events | physical_mask_xor_zero | policy_purity_ok | post_action_hash_ok |
| --- | --- | --- | --- | --- | --- | --- |
| B3-2 / DQN / PPO / edf / greedy_ept / static_rule | 1（task_id=1） | 1 | 3 | true | true | true |

说明：`intervention_audit()` 中的固定共同合法动作 trajectory probe（最多 20 步）仅为 Gym 环境侧固定动作探针，**不是实际策略轨迹**，本报告不把它作为策略轨迹证据；策略轨迹证据来自上表 `policy_path_audit()` 的真实策略调用。

---

## 6. 修改文件清单

| 文件 | 改动 |
| --- | --- |
| `sim/scenario_runner_v103f.py` | `_detached_snapshot`、`physical_state_snapshot`/`runner_physical_state_snapshot` detached 化；`_event_record` 新增 `post_policy_state_*`；`run_policy_v103f` 调整五阶段采样顺序与纯物理状态强制边界；`policy_path_audit` 按 6 条规则重写 |
| `sim/tests/test_policy_fixture.py` | 新增 `make_state_mutating_fixture`（测试专用受控攻击夹具） |
| `sim/tests/test_day4b_policy_state_boundary.py` | 新增，2 项针对性测试 A/B |
| `evidence/Day4B_P0_2_StateBoundary_Followup.md` | 本报告 |
| `evidence/Day4B_P0_2_boundary_tests.log` | 两项测试实际输出 |
| `evidence/Day4B_P0_2_path_audit_result.json` | 六类真实策略路径审计结果 |
| `SOURCE_MANIFEST_sha256.txt` | 刷新并逐字节校验 GitHub blob 0 mismatch |

Commit SHA：见下方「提交信息」section（推送后回填真实 SHA，不伪造）。

---

## 7. 提交信息与边界声明

- 源码整改 commit SHA：`a790c2f47164081f2b84cadb80db99c3feae1c66`（分支 `main`）；回填本报告的后续文档提交见 GitHub `main` HEAD，不在此自引用伪造 SHA。
- 校验：GitHub `HEAD` 上 manifest 全部条目 blob 原始字节 SHA256 逐条一致（0 mismatch）；隔离干净环境复跑 73 个受控 sim 文件 SHA256 0 mismatch、98 tests OK（见 `evidence/Day4B_clean_env_rerun.log`）。

限制与门禁：
- 本轮只证明"真实 runner 路径上三阶段状态边界可独立采集、比较和追责"，不构成 Gate A 验收；
- 同进程恶意代码直接改写私有结构、`_entries`/`_frozen`、函数 `__code__` 等仍属已声明的非沙箱限制；注册表启动未全局冻结仍为 P1；
- **5,790 仍 NO-GO**，等待审查线重新攻击后判定。
