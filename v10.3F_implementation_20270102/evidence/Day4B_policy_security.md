# Day 4-B evidence: 权限边界、快照隔离与 Runner 身份绑定

> **历史基线文档（已 superseded）**：本文仅记录 Day 4-B 初期 B1/B2/B3 状态。B4/B5 后续进展以 `Day4B_Independent_Adversarial_Audit_Fixes.md`、`Day4B_clean_env_rerun.log` 与第二轮 P0 整改报告 `Day4B_Round2_P0_Fixes.md` 为准。

日期：2027-01-02
范围：B1 PolicyContext 重构 + B2 Runner 权限绑定 + B3 反射/绕过测试；B4 审计字段补强与 B5 独立环境复跑尚未完成（为当时状态，见上方说明）。

## 环境（本地复跑记录，非独立第三方环境）

- Python: 3.14.3
- Platform: Windows-11-10.0.26200-SP0
- numpy: 2.3.5
- torch: 2.10.0+cpu
- gymnasium: 1.4.0
- stable-baselines3: 2.9.2
- sb3_contrib: 2.9.2
- branch: `v10.3f-implementation`
- git HEAD: `e123513d130e913c4e665850d1af9944b1b78e5e`
- 工作区：实现修改未提交（未 commit）；本文件不冒充独立干净环境复跑。

## 测试命令与结果

```bash
cd "07_仿真原型_可行性验证/sim"
python -m unittest discover -s tests -p "test_*.py"
```

```text
Ran 79 tests in 5.333s
OK
```

## B1：PolicyContext 重构为不可变快照

- `policy_context.py`：
  - `GuardedTask` / `GuardedPool` 改为 `@dataclass(frozen=True, slots=True)` 的**不可变决策快照**；
  - 快照只包含允许字段（任务字段、pool busy_frac/pending/min_avail/load_est），**不保存原始 task/pool 引用**；
  - 隐藏字段 `output_tokens`、`cloud_net`、`busy_count`、`busy_n` 等访问抛 `PermissionError`；
  - `GuardedTask.edge_allowed` 转为 tuple 副本；不可修改原始嵌套结构；
  - 快照无 `__dict__`（slots），`vars()` / `object.__getattribute__("_task")` 不能取得原始对象；
  - 文档明确：这不是恶意代码沙箱，只是受支持 runner 模型下的信息接口隔离；任意恶意同进程代码仍需进程隔离。
- `scenario_runner_v103f.run_policy_v103f` 通过 `guard_decision(ctx_name, ..., now=task.arrival)` 传递快照。

## B2：Runner 权限身份绑定

- `policy_context.py` 新增 `POLICY_CONTEXT_ALIASES` / `resolve_policy_context()`：策略身份白名单；未注册身份报错。
- 策略函数/对象带 `policy_context_name` 标签：
  - `static_rule` → Static
  - `nearest_feasible` / `edf` → EDF
  - `greedy_ept` / `feasible_greedy` → Greedy
  - `B3-1..6` → B3
  - `make_ppo_policy_v103f` → PPO
  - `make_dqn_policy_v103f` → DQN
- `run_policy_v103f`：
  - `policy_name` 必须能解析到白名单；否则 `ValueError`；
  - 若 callable 带 `policy_context_name` 且与传入身份不一致，直接 `ValueError`（Static 不能冒充 Greedy、B3 不能冒充 Static 等）；
  - 快照按解析后的实际策略身份构造。
- 新增测试 `tests/test_day4b_policy_security.py`：
  - `test_no_raw_task_reference` / `test_no_raw_pool_reference`
  - `test_no_dict_escape_and_nested_mutation`
  - `test_hidden_field_denied`
  - `test_policy_identity_binding`
  - `test_unknown_policy_rejected`
  - `test_ppo_dqn_raw_call_rejected`
  - `test_reflection_escape_raises_in_runner`

## 尚未完成 / 不宣称

- **B4**：intervention audit 的 `pre_state_hash` / `post_state_hash` / 完整物理状态字段尚未补齐；现有 `policy_path_audit` 仅检查首次 mask 差异前事件一致性；`environment_state_hash` 不是完整物理状态哈希。
- **B5**：尚无独立干净环境复跑；当前仅本地测试记录（同上）。
- Gate A 仍不自行宣布通过；**5,790 仍 NO-GO**。
