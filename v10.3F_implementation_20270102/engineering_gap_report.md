# v10.3-F 工程底座 · 差距报告（Day 1，2027-01-02）

> 目的：按 09 启动验收闭环表，先查清“v10.3-F 方案”和“当前实际代码”之间的差距；今天只建立新分支、补齐 26D/状态/mask 的独立模块与测试底座，**不启动 5,790、不声称任何硬门已通过**。

## 0. 基线与环境

- 仓库分支：`v10.3f-implementation`（从 `main` 创建；当前 HEAD `e123513d130e916c4e665850d1af9944b1b78e5e`）。
- 代码目录：`07_仿真原型_可行性验证/sim/`（完整代码在这里；GitHub 仓库只有节选）。
- 基线测试：修改前原有 `tests/test_*.py` **14 项全通过**（`python -m unittest discover -s tests -p "test_*.py"`）。
- 当前工作区注意：`sim/` 下 `config.py`、`calib/calib_v11.json`、`tests/test_generator.py` 及若干 calib 文件在本次工作前已有本地改动/未跟踪文件；本次未覆盖旧 18D 行为（仅给 `Task` 追加带默认值的场景字段）。
- 今日新增：`business_mask.py`、`load_state_model.py`、`obs_v103f.py`；测试 `test_action_mask.py`、`test_state_model.py`、`test_observation_26d.py`。
- 今日测试结果：**31 项测试全通过**（原 14 + 新 17）。

---

## 1. 差距清单（对照 09 闭环表）

| 编号 | 差距 | 代码证据（实际文件:行） | 现状/今日处理 | 状态 |
|---|---|---|---|---|
| G-01 | 26D 全链路仍为 18D | `gym_env.py:38` `shape=(18,)`；`:132` 终止 `np.zeros(18)`；`eval_ppo.py:36-39` build_obs 18D；`eval_ppo.py:24` OBS_VERSION 18b；`train_dqn.py` 直接建 18D env | 已新增 `obs_v103f.py`（26D 构造器 + schema）与 6 个单测；**gym_env/eval_ppo/evaluate_all/train_dqn/wrapper/日志均未迁移** | 修复中（模块层完成） |
| G-02 | 三任务 vs 四业务映射不一致 | `config.py:23-30` 只有 `alarm/inspection/qa`；`gym_env.py:22` TYPE_IDX 3 类；F 方案 §二表有 4 类 | 未改 A1 表；需要按 3 类一一映射（`alarm`=告警研判、`inspection`=巡检图像、`qa`=知识问答），删除/别名“实时监控辅助分析”，把“运行指挥辅助问答”并入 qa 或删除 | 待修 |
| G-03 | E3 运行状态条件化未接入生成器/环境 | `generator.py:185-249` 只有 NHPP + 时段形态 + `load_mult/burst_mult`；无 `fault_state/cloud_allowed`；grep `fault_state|cloud_allowed` 0 命中 | 已新增 `load_state_model.py`（normal/busy/abnormal、low/mid/high、fault 两状态、到达乘子）+ 4 个单测；**尚未接入 `generate()`/场景运行** | 修复中（模块层完成） |
| G-04 | 旧 action mask 未体现安全域约束 | `gym_env.py:110-112` 返回 `[bool(t.local_rule_ok), True, True, True]`；`eval_ppo.py:56` 同款 | 已新增 `business_mask.py`（business/physical/final=AND、E4-neutral 只关 business、无合法动作返回 None/记录约定）+ 7 个单测；**gym_env/eval_ppo/规则策略/DQN训练未接入** | 修复中（模块层完成） |
| G-05 | `_PoolView.busy_n()` 返回比例，污染 B3 阈值 | `env.py:124-125` 返回 `self._feat.busy_frac`；`env.py:62-63` `_Pool.busy_n` 返回整数；`policies.py:46-48` `_loads` 调 `busy_n()+pending_n()` | 尚未改；需要分设 `busy_count()`/`busy_frac()`，`_loads` 用整数计数，新增 `busy_frac*slots==busy_count` 单测 | 待修 |
| G-06 | 26D 观测信息尚未进入训练/评估 | `obs_view.py:21` `OBS_VERSION="18b"`；`obs_view.py:85-106` 18 维；`gym_env.py:73-85` `_obs` 调旧 build_obs_vector | 已新增 `obs_v103f.build_obs_vector_v103f`（基础 18 + 8 新维，已测）；尚未替换调用点 | 修复中（模块层完成） |
| G-07 | 状态/动作掩码未进入事件仿真 | `env.py:139-195` `Simulator.run` 直接接收 choose_layer，不检查 mask/无合法动作/日志 | 需在环境层统一 final_mask、保留 `unserved/rejected/forced_fallback` 日志；今日未改 | 待修 |
| G-08 | 奖励与论文指标可能错位 | `gym_env.py:122-127` reward 时延效用−能耗/超期按等级；`metrics.py:8-27` 仅按类型算 P95，无统一 L1 总体 P95 | 未改；需目标–指标对应表 + L1 总体 P95 + 奖励权重敏感性（09 N-P1-07/09） | 待修 |
| G-09 | 统计/训练/预注册未落 | F 方案无 F1–F6 数值、无 H-PA、无 5×30 双层口径；`train_dqn.py` 18D；`evaluate_all.py` 旧 18D/PPO 评估 | 未动；需 09 P0-05/P0-09/N-P0-04 与 GPT 五轮 N-P0-04 合并写死 | 待做 |
| G-10 | A6/交付/文档/偏离声明 | 09 P0-07/P0-12 尚未完成 | 未做；本轮只新增工程文档与测试，不改既有方案版本 | 待做 |

---

## 2. 今日新增文件与验证

### 新增（在 `07_仿真原型_可行性验证/sim/`）

- `business_mask.py`：`business_mask / physical_mask / final_mask / get_masks / legal_actions / fallback_action`。支持 E0/E1/E3/E4/E4-neutral；E4-neutral 只放开业务限制，保留 `local_rule_ok` 物理位。
- `load_state_model.py`：`StateSnapshot / RunStateModel / synthetic_load_index / load_level_from_index`；确定性状态时间线，供 E3/E4 接入。
- `obs_v103f.py`：`build_obs_vector_v103f`、`OBS_SCHEMA_V103F`、`OBS_VERSION_V103F="26d-v10.3F"`，基础 18D 原样保留 + pending/one-hot/fault/cloud 8 维。
- 测试：`tests/test_action_mask.py`（7）、`tests/test_state_model.py`（4）、`tests/test_observation_26d.py`（6）：共 17 个新测试。
- 对 `generator.Task` 追加带默认值的 `zone / cloud_allowed / edge_allowed` 字段（默认 `management / True / (True,True)`，旧 18D 调用行为不变）。

### 今日文档（在 `32_v10.3F_工程实现_20270102/`）

- `obs_spec_v10.3F_26D.md`：26 维总表、场景×新维取值、状态模型默认参数、信息集验证约束。
- 本文件 `engineering_gap_report.md`。
- `README_工程实现_20270102.md`。

### 验证命令与结果

```bash
cd 07_仿真原型_可行性验证/sim
python -m unittest discover -s tests -p "test_*.py"
# Ran 31 tests ... OK
```

---

## 3. 明确尚未完成（下一步 Day 2–4）

1. **Day 2：26D 全链路迁移**（N-P0-01）
   - 改 `gym_env.py`：`observation_space shape=(26,)`、`reset/step/terminal`（`np.zeros(26)`）、`_obs` 调 `build_obs_vector_v103f`、保存 `state`/`scenario`；`TYPE_IDX` 保持 3 类；
   - 改 `eval_ppo.build_obs`/`make_ppo_policy`、`evaluate_all.run_policy`、`train_dqn`、wrapper/日志；加 `test_observation_26d` 全链路测试；
   - 旧 18D checkpoint 拒绝加载为 26D（obs_version 校验）。
2. **Day 3：E3 状态接入 + mask 落地**
   - 在 `generator.generate()` 增加可选 `state_model`/`scenario`（默认不改旧行为）；E3/E4 用 `arrival_multiplier` 调制告警到达并记录状态；
   - 用 `business_mask.get_masks` 替换 `gym_env.action_masks`、`eval_ppo.make_ppo_policy`、规则策略选择；训练/argmax/replay-target 全用 final_mask；`env.step` 不再静默把非法 local 映射到 edge1（改为记录 `unserved/rejected/forced_fallback`）；
   - 修 `_PoolView.busy_n()`（G-05）。
3. **Day 4–5：E4-neutral 配对与硬门**
   - 同 task_id/到达/状态逐项验证；测绑定率/ΔA_t；B3 干预机会日志；PolicyContext；E0 回归 1e-9。
4. **Day 6–9：Pilot 31–40 → 修复后 51–60 → 预注册冻结 → GO/NO-GO**（按 09 闭环表）。

> 本次只做 Day 1 工程底座；不启动 5,790、不改论文主张、不宣称四项硬门通过。所有 09 表 P0 仍按“待验收/待修”处理。
