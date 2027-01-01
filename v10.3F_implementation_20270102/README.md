# v10.3-F 工程实现代码快照（2027-01-02 / Day 1）

> 仓库位置：`Xiaojieappocalyse/thesis-v10-review` → `v10.3F_implementation_20270102/`
> 本地工作分支：`v10.3f-implementation`（创建时 HEAD `e123513d130e916c4e665850d1af9944b1b78e5e`）
> 状态：**Day 1 工程底座，不是可冻结版本**；尚未通过任何启动硬门，未启动 5,790 确认性实验。

## 内容

- `obs_spec_v10.3F_26D.md`：26D 观测规范草稿（18b 基础 18 维 + 8 新维；无 dim27/E2）。
- `engineering_gap_report.md`：代码 vs v10.3-F 的差距清单（含实际行号、已完成/未完成、下一步）。
- `sim/`：仿真代码快照（仅源代码/测试/最小配置；**不含 models、logs、results、datasets、secrets**）。
  - 新增模块：`business_mask.py`、`load_state_model.py`、`obs_v103f.py`
  - 新增测试：`tests/test_action_mask.py`、`tests/test_state_model.py`、`tests/test_observation_26d.py`
  - 修改：`generator.py` 的 `Task` 追加带默认值的 `zone / cloud_allowed / edge_allowed`（旧 18D 行为不变）
  - 其余为原有 18D 代码快照（未覆盖旧行为）。
- `SOURCE_MANIFEST_sha256.txt`：本次上传文件清单与 SHA256。
- `PROMPT_代码五轮黑盒审查.md`：给其他模型做 5 轮黑盒代码审查的可粘贴提示词。
- `PLAN_Day2-4_工程销账_20270102.md`：按 GPT 五轮代码审查 + 作者四点修正整理的 Day 2–4 工程销账计划。
- `PLAN_Day3_20270102.md`：Day 3 执行计划（D3-0 收尾 D2-1、E4 配对、final_mask 全路径、事件日志、PolicyContext）。
- `DAY3_进展_20270102.md`：Day 3 实现进展与未关闭项；`evidence/Day3_evidence.md` 为测试证据。

## 本地运行测试

```bash
cd sim
python -m unittest discover -s tests -p "test_*.py"
```

Day 1 结果：**31 tests OK**（原 14 + 新 17）。
依赖：Python 3.14（本地）、numpy、scipy；部分训练/评估脚本依赖 gymnasium / stable-baselines3 / sb3-contrib（本地均已安装）。

## 关键未完成（仍待验收）

- `gym_env.py` / `eval_ppo.py` / `evaluate_all.py` / `train_dqn.py` 仍为 18D 接口；26D 仅独立模块 + 单测。
- `generator.py` 尚未接入 `load_state_model` 的状态条件化到达。
- `business_mask.py` 尚未接入环境/策略/训练；`_PoolView.busy_n()` 仍返回 `busy_frac`。
- 统计预注册（F1–F6/H-PA/5×30 双层）、A1 三任务映射、A6/prereg、B3 兜底/日志、E4-neutral 配对验收未完成。
- **不要启动 5,790；先按 `09_启动验收闭环表` 与 `engineering_gap_report.md` §3 完成 Day 2–4 硬门。**

## 相关评审资料（同仓库）

- `v10.3-F_路线评估_20270102/00_方案_GPT_v10.3-F_20270102.md`
- `v10.3-F_路线评估_20270102/09_启动验收闭环表_v10.3-F.1_20270102.md`
- `05_代码关键节选.md`（旧 18D 节选，仍可用于核对）
