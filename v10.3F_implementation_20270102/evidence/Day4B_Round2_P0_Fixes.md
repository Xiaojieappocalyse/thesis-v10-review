# Day 4-B 第二轮独立对抗性核验整改：两个 P0（开发者侧提交，非验收结论）

日期：2027-01-02
角色边界：开发者线仅提交实现、运行与自测证据；**不自行宣布 Gate A 通过，5,790 仍 NO-GO**。
审查基准：审查线基于 `4cfd0b301a5ab9f1bca1cb98387215c9de48e1ae`（其后交接文档提交 `f7edefa8c23968905b8bb91b333004a4e4b71a71`）。

---

## P0-1：公开注册入口绕过可信身份绑定 —— 已关闭

### 根因确认

审查线指出 `policy_context.py` 中 `register_factory_policy` / `register_test_policy` 自动替调用方提供 `_REGISTRY_TOKEN`，外部 lambda 可先调用 `register_test_policy("Greedy", lambda)` 再通过 `run_policy_v103f` 的 `verify`。该缺陷成立。

### 整改

1. **删除两个公开自动供 token 函数**：`policy_context.py` 不再导出 `register_factory_policy`、`register_test_policy`。
2. **受控调用模块白名单 + 私有实现标记**：新增 `_tag_trusted_impl(identity, impl, *, source)`（模块私有），要求直接调用者模块 ∈ `{"policies_v103f", "eval_v103f", "test_policy_fixture"}`，为 impl 打上私有 `_trusted_impl_marker` 后才登记；`TrustedPolicyRegistry.register` 与 `verify` 均强制校验该标记。
3. **测试专用注册能力移出生产模块**：新建独立测试夹具 `sim/tests/test_policy_fixture.py`，仅提供 `make_fixture_policy(identity, behavior)`，行为限定在 `FIXTURE_BEHAVIORS` 枚举内，**不接受外部 callable**。原有测试中的 lambda 全部改为固定行为桩。
4. **生产唯一入口不接受 callable**：新增 `scenario_runner_v103f.build_trusted_policy` 与 `run_policy_by_id(tasks, policy_name, ...)`，签名中无 `choose_layer`/`impl` 参数，策略实现由内部可信工厂按策略 ID 创建；`evaluate_v103f.evaluate_v103f` 已改用该入口。
5. **覆盖函数 `__code__` 替换风险**：`verify` 同时校验私有标记、对象 `is` 身份与标签快照；函数体替换（`__code__`）属同进程恶意代码范畴，仍明确列为非沙箱限制。

### 对抗验证

`test_day4b_trusted_registry.py::test_public_registration_api_removed_and_runtime_lambda_rejected`：断言两个公开注册函数不存在；运行期 lambda 即使伪造 `policy_context_name="Greedy"` 并调用 `_tag_trusted_impl` 也被 `PermissionError` 拒绝、传入 runner 被 `ValueError` 拒绝；`run_policy_by_id` 签名不含 callable 参数。

### 关于"多实例 vs 冻结"

注册表以 `id(impl)` 为键，允许同一身份由受控工厂创建多个实例并逐实例绑定；`freeze_trusted_policies()` 供显式锁定。生产评估按 seed 重复调用工厂，故未在模块导入时全局冻结。**运行期不存在可接受外部 callable 的公开注册入口**，这是本轮关闭 P0-1 的实际机制；全局启动冻结仍未启用，保留为 P1。

---

## P0-2：B4 完整物理状态审计未覆盖实际策略运行轨迹 —— 已关闭

### 根因确认

审查线指出：(a) `intervention_audit()` 只做单次共同动作 probe；(b) `policy_path_audit()` 未逐事件比较 pre/post 物理状态哈希；(c) 事件级 `environment_state_hash` 未纳入外生 `state_model` 状态/时间线。全部成立。

### 整改

1. **事件级完整物理快照**：新增 `runner_physical_state_snapshot(pools, tasks_physical, t, ai, state_model, scenario, task)`，覆盖静态任务流物理哈希、**外生状态模型时间线哈希 `state_model_sha256` 与当前状态 `state_model_current`**、当前任务物理属性哈希、时间/到达索引、三个池的 `slots/busy/pending/out`。`runner_physical_state_hash` 改为对完整快照求 SHA256。
2. **每个决策事件记录 pre/post**：`run_policy_v103f` 在每次决策前记录 `pre_state_snapshot`/`pre_state_hash`，动作执行后记录 `post_state_snapshot`/`post_state_hash`；`environment_state_hash = pre_state_hash`。`unserved` 事件 `post == pre`。
3. **路径审计逐事件验证**：`policy_path_audit()` 在首次业务 mask 差异前逐事件比较完整 pre/post 快照与哈希；并且**对两臂执行相同动作的每一个事件**逐事件比较 pre/post 快照与哈希，结果记入 `pre_post_hash_prefix_equal`、`prefix_events_checked`、`hash_checked_events`。新增可选 `state_model_neu` 参数以支持两臂外生状态独立篡改测试。
4. **多步共同动作轨迹 probe**：`intervention_audit()` 在单次 probe 之外新增最多 20 步连续共同合法动作轨迹 probe（`trajectory_probe`），逐步比较 pre/post 物理快照、reward 与 executed；`assert_intervention_boundary` 校验其 `all_equal`。

### 负向验证

`test_day4b_intervention_negative.py::test_event_level_pre_post_hash_covers_state_model_and_detects_tamper`：验证每个事件含 `state_model_sha256`/`state_model_current`/`task_physical_sha256` 与 64 位 pre/post 哈希；正常配对路径审计通过；篡改一臂外生状态模型时间线后，首次业务干预前物理哈希不一致，`policy_path_audit` 抛 `AssertionError`。

---

## 测试与复跑

```bash
cd "E:/临时/26大四上/毕业论文/07_仿真原型_可行性验证/sim"
C:\Python314\python.exe -m unittest discover -s tests -p "test_*.py"
# Ran 96 tests in ~5s — OK（原 94 + 针对两个 P0 的 2 项）
```

隔离干净环境复跑日志见 `evidence/Day4B_clean_env_rerun.log`。

## 变更文件（GitHub 路径前缀 `v10.3F_implementation_20270102/`）

- `sim/policy_context.py`（删除公开注册函数、白名单与私有标记）
- `sim/policies_v103f.py`、`sim/eval_v103f.py`（改用 `_tag_trusted_impl`）
- `sim/evaluate_v103f.py`（改用生产入口 `run_policy_by_id`）
- `sim/scenario_runner_v103f.py`（`build_trusted_policy`/`run_policy_by_id`、事件级 pre/post 完整物理快照、路径审计逐事件哈希、多步轨迹 probe）
- `sim/tests/test_policy_fixture.py`（新增独立测试夹具）
- `sim/tests/test_day3_integration.py`、`test_day4_p0.py`、`test_day4b_policy_security.py`、`test_day4b_intervention_negative.py`、`test_day4b_trusted_registry.py`
- `evidence/Day4B_Round2_P0_Fixes.md`（本报告）、`evidence/Day4B_clean_env_rerun.log`、`evidence/Day4B_policy_security.md`（标注历史版本）、`SOURCE_MANIFEST_sha256.txt`

## 仍保留的限制与未关闭项

- 同进程恶意代码可直接改写模块私有结构、`_entries`/`_frozen` 或函数 `__code__`，不属本信息接口隔离模型（非沙箱，P1 限制不变）。
- 注册表未在进程启动时全局冻结（P1），原因见上。
- `Day4B_policy_security.md` 为 Day 4-B 基线历史文档，B4/B5 结论以本报告及 `Day4B_Independent_Adversarial_Audit_Fixes.md`、`Day4B_clean_env_rerun.log` 为准。
- Gate A 不自行宣布通过；T7 E0 黄金回归、C-03 E1 口径冻结、统计预注册、26D 正式评估 CLI/CSV 仍开放；**5,790 NO-GO**。
