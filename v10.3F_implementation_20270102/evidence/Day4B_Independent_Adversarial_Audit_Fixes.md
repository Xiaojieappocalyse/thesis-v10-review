# Day 4-B 独立对抗性核验整改证据（开发者侧提交，非验收结论）

日期：2027-01-02
角色边界：本文件由**开发者线**产出，仅证明实现、运行与自测证据；**不自行宣布 Gate A / 5,790 通过**，等待审查线做第二轮对抗性核验。
当前门禁：**5,790 NO-GO**（保持不变）。

## 交付清单对照（对照审查者 0/7 清单）

| # | 交付项 | 状态 | 证据位置 |
|---|---|---|---|
| 1 | 可信策略注册表及身份绑定测试 | 已实现 | `sim/policy_context.py`、`sim/policies_v103f.py`、`sim/eval_v103f.py`、`sim/scenario_runner_v103f.py`、`sim/tests/test_day4b_trusted_registry.py`（8 tests） |
| 2 | checkpoint 临时目录修复 | 已实现 | `sim/tests/test_day4_checkpoint.py`（`tempfile.TemporaryDirectory`，不覆盖/删除已有文件） |
| 3 | 完整 pre/post 物理状态审计 | 已实现 | `sim/scenario_runner_v103f.py::physical_state_snapshot`、`physical_state_hash`、`runner_physical_state_hash`、`intervention_audit`、`assert_intervention_boundary` |
| 4 | E4/E4-neutral 干预边界负向测试 | 已实现 | `sim/tests/test_day4b_intervention_negative.py`（7 tests） |
| 5 | 干净环境独立复跑日志 | 已实现（范围见限制） | `evidence/Day4B_clean_env_rerun.log`（71 个受控 sim/ 文件 SHA256 全匹配；94 tests OK） |
| 6 | 源码 SHA256 manifest 更新 | 已实现 | `SOURCE_MANIFEST_sha256.txt`（最终 86 条，全量 SHA256 与实际文件 0 mismatch） |
| 7 | 独立审计报告和 GitHub commit SHA | **已交付** | 本报告已产出并上传至 `https://github.com/Xiaojieappocalyse/thesis-v10-review`（分支 `main`）；源码与全部整改的首轮提交 SHA：`5ac87f53fef772b5f511cfaca79cb8256dbee9ff`；紧随其后的回填提交更新 `SOURCE_MANIFEST_sha256.txt` 与本报告 |

## 逐条回应审查者第二轮攻击边界

1. **自定义 callable 是否能伪装成合法策略** → 不能。`TrustedPolicyRegistry` 仅接受本模块私有 token 注册；`run_policy_v103f` 调用 `TRUSTED_POLICIES.verify(policy_name, choose_layer)`，要求 callable 对象已登记。仅设置 `policy_context_name = "Greedy"` 的 lambda 被拒绝（`ValueError`）。测试：`test_spoofed_callable_with_forged_tag_rejected`。
2. **注册后的策略对象是否还能被替换或篡改** → 不能借原身份执行。注册表按 `id(impl)` + `impl is entry.impl` + 标签快照比对；替换策略字典项、修改函数或 `B3Policy` 实例的 `policy_context_name`、无 token 直接写注册表、修改 `POLICY_CONTEXT_ALIASES`（现为 `MappingProxyType`）均失败。测试：`test_registered_policy_object_replacement_rejected`、`test_registered_policy_tag_tampering_rejected`、`test_direct_registry_write_and_alias_mutation_denied`、`test_frozen_registry_rejects_new_or_replaced_implementations`。
3. **快照是否存在间接可变引用** → `GuardedTask`/`GuardedPool` 为 `frozen=True, slots=True`，字段全为标量或 tuple；逐 slot 引用图检查不含 `Task`/`_Pool`/`_PoolView`/list/dict/set，修改源对象不影响快照。测试：`test_no_raw_objects_in_referent_graph`、`test_mutation_of_source_does_not_affect_snapshot`。
4. **pre_state_hash 是否真的覆盖全部关键物理状态** → 覆盖 `seed0`、`task_index`、`tasks_physical_sha256`（含 output_tokens/cloud_net/tf/deadline 等全部物理任务属性）、`state_model_sha256`、`edge_avail`、`cloud_avail`、`chains_triples`、`events_heap`、`rng_state`、`obs_1_25`；不含业务 mask/观测 dim26（干预允许变化项）。逐字段篡改均导致哈希变化且边界断言失败。事件侧 `environment_state_hash` 由 `runner_physical_state_hash` 计算真实物理状态哈希，不再是请求/动作字符串摘要。测试：`test_pre_post_hash_covers_all_key_physical_state`、`test_event_environment_state_hash_is_real_physical_hash`。
5. **审计是否能识别故意篡改的物理状态** → 能。对任务物理属性、状态时间线、初始 `edge_avail`/`cloud_avail`/`chains`/`_events`/任务指针、非业务 `physical_mask`（`local_rule_ok`）以及注入篡改的 `pre_state_snapshot` 的完整负向测试全部通过。测试：`TestInterventionBoundaryNegative`（5 项）。
6. **checkpoint 测试是否会碰到已有文件** → 不会。改用唯一 `tempfile.TemporaryDirectory(prefix="v103f_qa_ckpt_")`，断言临时目录不在 `sim/tests` 内、目标文件初始不存在、退出后目录整体清理。
7. **manifest 是否和实际提交内容一致** → 已核验：本地干净环境复跑从 manifest 复制 71 个 sim/ 受控文件，SHA256 mismatch 为 `[]`；GitHub `main` 上 86 个受控条目的 blob 原始字节 SHA256 与 `SOURCE_MANIFEST_sha256.txt` 逐条一致（0 mismatch）。仍请审查线独立复核。

## 测试与复跑

本地工作区（Python 3.14.3 / `C:\Python314\python.exe`）：

```bash
cd "07_仿真原型_可行性验证/sim"
C:\Python314\python.exe -m unittest discover -s tests -p "test_*.py"
# Ran 94 tests in ~7s — OK（原 79 + 新增 15）
```

隔离干净目录复跑（仅 manifest 受控 sim/ 文件副本，`-E` 忽略 PYTHON* 环境变量）：详见 `evidence/Day4B_clean_env_rerun.log`，94 tests OK，SHA256 mismatch 0。

> 环境注意：WorkBuddy 内置 `python`（3.13.12）缺少 numpy/gymnasium，会产生 12 个 import error；必须使用 `C:\Python314\python.exe`。

## 限制与未关闭项（不宣称）

- **不是第三方独立环境**：干净复跑在本地临时目录完成，非 GitHub checkout、非审查者独立硬件/账号；B5 的“独立第三方复跑”仍需审查线判定。
- **不是恶意代码沙箱**：同进程内若代码直接改写模块私有结构或源码，本接口隔离不提供防护；对抗任意恶意代码仍需进程隔离。
- **GitHub 交付**：已推送到 `https://github.com/Xiaojieappocalyse/thesis-v10-review` 的 `main` 分支（源码提交 `5ac87f53fef772b5f511cfaca79cb8256dbee9ff`，随后回填 manifest 与本报告）；审查线独立核验尚未开始，**不因此宣称验收通过**。
- 原有开放项保持不变：Gate A 不自行宣布通过；T7 E0 黄金回归、C-03 E1 语义冻结、统计预注册（F1–F6/H-PA/5×30）、26D 正式评估 CLI/CSV 仍未关闭；**5,790 仍 NO-GO**。

## 本次变更文件（已提交至 GitHub main）

- `07_仿真原型_可行性验证/sim/policy_context.py`
- `07_仿真原型_可行性验证/sim/policies_v103f.py`
- `07_仿真原型_可行性验证/sim/eval_v103f.py`
- `07_仿真原型_可行性验证/sim/scenario_runner_v103f.py`
- `07_仿真原型_可行性验证/sim/tests/test_day3_integration.py`（lambda 显式登记）
- `07_仿真原型_可行性验证/sim/tests/test_day4_p0.py`（同上）
- `07_仿真原型_可行性验证/sim/tests/test_day4b_policy_security.py`（同上）
- `07_仿真原型_可行性验证/sim/tests/test_day4_checkpoint.py`
- `07_仿真原型_可行性验证/sim/tests/test_day4b_trusted_registry.py`（新增）
- `07_仿真原型_可行性验证/sim/tests/test_day4b_intervention_negative.py`（新增）
- `32_v10.3F_工程实现_20270102/SOURCE_MANIFEST_sha256.txt`
- `32_v10.3F_工程实现_20270102/evidence/Day4B_clean_env_rerun.log`（新增）
- `32_v10.3F_工程实现_20270102/evidence/Day4B_Independent_Adversarial_Audit_Fixes.md`（本文件）
