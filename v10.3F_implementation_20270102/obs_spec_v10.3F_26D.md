# v10.3-F 26D 观测规范（草稿，2027-01-02）

> 状态：工程实现草稿（Day 1）；尚不是冻结版。实现位置：`07_仿真原型_可行性验证/sim/obs_v103f.py`。
> 版本常量：`OBS_VERSION_V103F = "26d-v10.3F"`；总维数 `26`，**无 dim27 / 无 E2 / 无 cross_zone_delay_ratio**。
> 基准：`obs_view.py` 的 `OBS_VERSION="18b"` 的 18 维作为 1–18 维原样保留；在其后追加 8 维。
> 依据：v10.3-F §三（`26D = 18 + 3 + 3 + 1 + 1`）与 09 启动验收闭环表 P0-03/N-P0-01。

---

## 1. 维度总表（26 维）

### 1.1 基础 18 维（1–18，保持 18b 不变）

| 维 | 名称 | 公式/归一化 | 范围 | 数据来源 | 决策可见 | 未来信息 |
|---:|---|---|---|---|---|---|
| 1 | alarm one-hot | 1 若 `type_key=="alarm"` | {0,1} | Task | 是 | 否 |
| 2 | inspection one-hot | 1 若 `type_key=="inspection"` | {0,1} | Task | 是 | 否 |
| 3 | qa one-hot | 1 若 `type_key=="qa"` | {0,1} | Task | 是 | 否 |
| 4 | data_bytes | `data_bytes / 3e6` | [0,1] | Task | 是 | 否 |
| 5 | input_tokens | `input_tokens / 1200` | [0,1] | Task | 是 | 否 |
| 6 | output_est | `(output_est or output_tokens) / 800` | [0,1] | Task（估计值） | 是 | 否 |
| 7 | deadline | `deadline / 60` | [0,1] | Task | 是 | 否 |
| 8 | L1 indicator | 1 若 `level=="L1"` | {0,1} | Task | 是 | 否 |
| 9 | local_rule_ok | 1 若本地轻量规则可用 | {0,1} | Task | 是 | 否 |
| 10 | edge1 min_avail | `min(min_avail_rel/10, 3)` | [0,3] | PoolFeat | 是 | 否 |
| 11 | edge1 busy_frac | `busy_count / slots` | [0,1] | PoolFeat | 是 | 否 |
| 12 | edge2 min_avail | `min(min_avail_rel/10, 3)` | [0,3] | PoolFeat | 是 | 否 |
| 13 | edge2 busy_frac | `busy_count / slots` | [0,1] | PoolFeat | 是 | 否 |
| 14 | cloud min_avail | `min(min_avail_rel/10, 3)` | [0,3] | PoolFeat | 是 | 否 |
| 15 | cloud busy_frac | `busy_count / slots` | [0,1] | PoolFeat | 是 | 否 |
| 16 | tf1 | `clip((tf1-0.75)/0.5, 0, 1)`；`mask_tf=True` 时 0.5 | [0,1] | Task | 是 | 否 |
| 17 | tf2 | `clip((tf2-0.75)/0.5, 0, 1)`；`mask_tf=True` 时 0.5 | [0,1] | Task | 是 | 否 |
| 18 | progress | `clip(now/(SIM_HOURS*3600), 0, 1)` | [0,1] | 仿真时钟 | 是 | 否 |

> 1–18 维与 `obs_view.build_obs_vector()` 完全一致（`obs_v103f.build_obs_vector_v103f` 直接调用它并拼接新 8 维）；旧 18D 行为保留，不覆盖。

### 1.2 新增 8 维（19–26，v10.3-F）

| 维 | 名称 | 公式/编码 | 范围 | 来源/生成 | 场景取值 | 决策可见 |
|---:|---|---|---|---|---|---|
| 19 | edge1_pending | `p/(1+p)`，`p=max(0, PoolFeat.edge1.pending)` | [0,1) | 完美侧：预约链 `pending`；受限侧：`PoolFeat.pending`（噪声后）；原始 pending 全量入日志 | E0/E1 也按池状态计算（非恒定）；E3/E4/E4-neutral 随过程 | 是 |
| 20 | edge2_pending | `p/(1+p)` | [0,1) | 同上 | 同上 | 是 |
| 21 | cloud_pending | `p/(1+p)` | [0,1) | 同上 | 同上 | 是 |
| 22 | grid_load_low | one-hot: `grid_load_level==0` | {0,1} | `RunStateModel.at(t)` or 场景常量 | E0/E1 恒 `[1,0,0]`；E3/E4/E4-neutral 随状态 | 是 |
| 23 | grid_load_mid | one-hot: `grid_load_level==1` | {0,1} | 同上 | 同上 | 是 |
| 24 | grid_load_high | one-hot: `grid_load_level==2` | {0,1} | 同上 | 同上 | 是 |
| 25 | fault_state | 0/1 | {0,1} | `RunStateModel.at(t)` or 场景常量 | E0/E1 恒 0；E3/E4/E4-neutral 随状态 | 是 |
| 26 | cloud_allowed | 0/1；同步进入 business mask | {0,1} | Task.`cloud_allowed`（E1/E4）；E0/E3/E4-neutral 强制 1 | E0/E3/E4-neutral=1；E1/E4 按任务假设许可 | 是 |

**关键约束**：
- 19–21 维不是原始 pending 计数；归一化 `p/(1+p)` 保证有界且单调；日志必须同时记录原始 `pending`（整数/浮点来源标记）与归一化值。
- 22–24 维严格 one-hot（三者之和=1）；不得出现 all-zero。
- 26 维 `cloud_allowed` 与 `business_mask[3]`（cloud 动作）必须同源；E4-neutral 只将业务 mask 放开（dim26=1），不改 19–25 与任务流。
- `zone` 仅为任务元数据，不占观测维（无第 27 维）。
- 缺失值：正式路径不允许 NaN/Inf；`obs_v103f` 输出 `float32`，发现 NaN 应在测试中失败。不得用未来信息。

---

## 2. 场景 × 新增维取值（单一事实来源草稿）

| 场景 | 安全域业务约束 | grid_load_level (22–24) | fault_state (25) | cloud_allowed (26) | 运行状态到达 |
|---|---|---|---|---|---|
| E0 通用 MEC | 关 | 恒 low `[1,0,0]` | 恒 0 | 1 | 否（现有 generate 默认） |
| E1 仅安全域 | 开 | 恒 low `[1,0,0]` | 恒 0 | 按任务 `cloud_allowed` | 否 |
| E3 仅运行状态 | 关 | 由 `RunStateModel` 给出 | 由 `RunStateModel` 给出 | 1 | 是（接入后） |
| E4 主场景 | 开 | 由 `RunStateModel` 给出 | 由 `RunStateModel` 给出 | 按任务 `cloud_allowed` | 是（接入后） |
| E4-neutral | 关（反事实） | 与 E4 同一状态记录 | 与 E4 同一状态记录 | 强制 1 | 与 E4 完全相同任务流（同 task_id/到达/状态） |

> E2 不启用；无 dim27 / cross_zone_delay_ratio。E4 = E1 + E3 仅为场景组合定义，不预设线性可加。
> E4-neutral 的用途：只关闭安全域业务 mask 做反事实；不得改写 `zone`、任务属性、到达、负荷/故障状态。

---

## 3. 运行状态模型（E3/E4；`load_state_model.py` 当前默认，研究假设）

| 项 | 当前默认（待预注册冻结） | 说明 |
|---|---|---|
| 网格负荷指数 | 双峰合成曲线（9 点 / 20 点；与 generator `_synth_shape` 同形） | 不是真实电网曲线；若未来用公开曲线，需在预注册写来源/阈值 |
| 离散阈值 | low < 0.45 ≤ mid < 0.65 ≤ high | 研究假设；冻结前不得按结果调整 |
| 采样步长 | 60 s | 状态时间线 0..horizon（默认 7200 s，121 点） |
| 故障过程 | 正常↔故障两状态马尔可夫；每步 `p_enter=0.02`、`p_exit=0.20` | 研究假设；独立 RNG（seed 派生 `seed ^ 0x5A17F103`） |
| 状态标签 | fault=1→abnormal；否则 high→busy；否则 normal | 用于 E3/E4 状态展示/日志，不另占观测维 |
| 告警到达调制 | `λ_alarm(t)=λ0×f_load(level)×f_fault(fault)`；`f_load={low:1.0,mid:1.5,high:2.0}`，`f_fault={0:1.0,1:2.5}` | 当前仅在 `RunStateModel.arrival_multiplier()` 提供；**generator 尚未接入**（见 gap report） |

> 这些数值均为研究者设定的仿真假设，不代表真实电网负荷概率、真实故障规律或企业部署参数。

---

## 4. 信息集与验证（待接入 PolicyContext）

- 目标：DQN、feasible-greedy、B3、EDF、Static 都只能读取声明字段；`PolicyContext` 逐策略表必须在 F.1 冻结（09 闭环 E-04）。
- 当前 `obs_v103f` 对所有策略输出同一 26D 向量；greedy 仍用 `_loads()` 读取 `PoolFeat`（其 `busy_n` 缺陷见 gap report，待修）。
- 已实现单测：`tests/test_observation_26d.py`（26D 形状、基础 18D 不变、pending、one-hot、fault、cloud_allowed、E4-neutral、场景常量）。
- 待做硬门：`gym_env.observation_space`/reset/step/terminal、`eval_ppo.build_obs`、`evaluate_all`、`train_dqn`、Replay Buffer、wrapper、日志全部迁移到 26D；旧 18D checkpoint 不得加载进 26D 评估（N-P0-01）。

---

## 5. 版本记录

| 版本 | 日期 | 变更 |
|---|---|---|
| 草稿 v0.1 | 2027-01-02 | 初稿：18b + 8 维 = 26D；新增模块 `obs_v103f.py`/`business_mask.py`/`load_state_model.py` + 17 个新单测 |
