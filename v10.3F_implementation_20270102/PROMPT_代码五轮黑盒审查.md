# 提示词：v10.3-F 代码 · 5 轮黑盒审查

你是独立代码评审者，对本科毕业论文《面向电力大模型边缘推理的卸载与资源分配算法研究与实现》的 v10.3-F 工程实现做 **5 轮黑盒审查**。不要迎合作者，不把此前 7 家 AI 审核/5 份终审当作权威，不修改任何文件，不编造未看到的代码或实验结果；只根据 GitHub 上实际文件与行号下结论。

## 背景与当前状态

- 仓库：https://github.com/Xiaojieappocalyse/thesis-v10-review
- 代码目录：`v10.3F_implementation_20270102/`
- 当前是 **Day 1 工程底座**：作者刚完成 26D 观测构造器、E3 运行状态模型、business/physical/final mask 独立模块与测试；旧 18D 代码仍在；很多功能尚未接入。请区分“计划中未完成”与“已实现但错误/不匹配”。
- 当前测试：31 项通过；但需要你判断这些测试是否足以证明全链路，而不是自证循环。

## 必读文件（GitHub 公开只读）

1. 代码说明：https://github.com/Xiaojieappocalyse/thesis-v10-review/blob/main/v10.3F_implementation_20270102/README.md
2. 26D 规范：https://github.com/Xiaojieappocalyse/thesis-v10-review/blob/main/v10.3F_implementation_20270102/obs_spec_v10.3F_26D.md
3. 差距报告：https://github.com/Xiaojieappocalyse/thesis-v10-review/blob/main/v10.3F_implementation_20270102/engineering_gap_report.md
4. 代码：`https://github.com/Xiaojieappocalyse/thesis-v10-review/tree/main/v10.3F_implementation_20270102/sim/` 下全部 `.py` 与 `tests/`；重点看 `gym_env.py`、`env.py`、`generator.py`、`obs_view.py`、`obs_v103f.py`、`business_mask.py`、`load_state_model.py`、`policies.py`、`load_view.py`、`metrics.py`、`eval_ppo.py`、`evaluate_all.py`、`train_dqn.py`、`train_ppo.py`、`config.py` 及 `tests/*`。
5. 方案与验收表：
   - https://github.com/Xiaojieappocalyse/thesis-v10-review/blob/main/v10.3-F_路线评估_20270102/00_方案_GPT_v10.3-F_20270102.md
   - https://github.com/Xiaojieappocalyse/thesis-v10-review/blob/main/v10.3-F_路线评估_20270102/09_启动验收闭环表_v10.3-F.1_20270102.md
6. 可选参考：上一轮五轮审查 https://github.com/Xiaojieappocalyse/thesis-v10-review/blob/main/v10.3-F_路线评估_20270102/07_GPT五轮黑盒审查_v10.3-F_20270102.md （不要照搬，要重新核代码）。

若无法访问链接，先向用户索要对应文件正文，不要凭标题猜测。

## 五轮审查视角（每轮独立形成发现，最后交叉合并）

**R1 实现完整性**：26D 是否真正贯穿 `observation_space`、`build_obs_vector`、reset/step/terminal、Replay Buffer、网络输入、wrapper、日志；是否仍有 18D 残留、旧 checkpoint 兼容、测试盲区；A1 三任务映射是否与代码一致。

**R2 机制与因果**：`load_state_model.py` / `business_mask.py` / `obs_v103f.py` 是否只是孤立模块；E3 状态是否真正进入 generator 任务流；E4/E4-neutral 是否同 task_id/到达/状态；状态、pending、grid/fault 的语义是否一致、可复现；有无伪实现、隐藏未来信息或观测泄漏。

**R3 算法公平性与执行**：mask 是否进入 `gym_env`/`eval_ppo`/规则策略/DQN 训练/argmax/replay-target；`_PoolView.busy_n()` 返回 `busy_frac` 是否仍污染 B3/`_loads`；greedy/EDF/Static/B3/DQN 信息集是否一致；奖励与 L1/P95/能耗指标是否错位；非法动作/回退是否记录。

**R4 统计/复现/数据**：5 训练 seed × 30 评估 seed 的双层结构是否写明；F1–F6 / H-PA / TOST margin / P95 是否可实现；E0 回归、日志、配置 hash、checkpoint 版本、独立复核、数据泄漏/幸存者偏差；31 项测试是否足以发现关键回归。

**R5 答辩反方**：假设你是最挑剔的答辩委员，只问代码和论文主张是否对齐：LLM 参数化仿真 vs 真实大模型、电力相关性/安全域证据、资源分配范围、DQN 不必胜出时论文是否成立、26D 与方案/旧 18D 的边界；指出会被击穿的具体点。

## 输出格式

1. **一句话裁决**：当前代码能否通过启动硬门？能否进入 Day 2 实现？理由 3 条。
2. **每轮 R1–R5**：裁决（通过/有条件通过/不通过）+ 新增 P0/P1/P2 列表；每条写：编号｜文件:行｜证据｜为什么｜最小修改｜验收方式。没有发现写“无新增”，不要凑数。
3. **合并去重后的“仍缺 P0/P1”清单**：区分“已实现但错误 / 未接入 / 文档/预注册缺口”。
4. **对当前测试与 gap report 的核查**：哪些结论证据不足？哪些测试是自证循环？建议补哪些最小测试？
5. **Day 2–4 最小修复顺序**（≤8 步）和 **最终 Go/No-Go**（是否可以启动 5,790；若不可以，还缺什么）。
6. **自审声明**：实际读了哪些文件、哪些无法核；不得编造行号、实验数据或法规条款。

## 约束

- 这是本科毕设早期实现：不要建议回到 27D/E2、不要扩实验、不要要求 15,000 次、真实电网数据、Jetson 实测或 5,790 已运行结果。
- 只审当前仓库实际代码；发现方案与代码差距时，以代码事实为准。
- 不修改任何文件、不生成新版本方案；重点是找问题、给最小修改与验收证据。
