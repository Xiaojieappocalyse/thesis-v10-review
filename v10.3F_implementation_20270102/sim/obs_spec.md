# obs 规格表（PPO 观测逐项定义与信息差分析 · 2026-11-30）

> 用途：A1 信息对称性核查的第一步。逐项定义 18 维观测，标出 PPO 与贪心基线（greedy EPT）之间的信息差，作为"三臂试点"的实验设置依据。

## 一、当前 obs（18 维，v4）

| # | 特征 | 定义/归一化 | greedy 是否同类信息 |
|---|---|---|---|
| 1–3 | 任务类型 one-hot | alarm / inspection / qa | ✅ 有 |
| 4 | 数据量 | data_bytes / 3e6 | ✅ 有 |
| 5 | 输入 token | input_tokens / 1200 | ✅ 有 |
| 6 | 输出 token | output_tokens / 800 | ✅ 有 |
| 7 | deadline | deadline / 60 | ✅ 有 |
| 8 | 时延等级 | L1=1，L2=0 | ✅ 有 |
| 9 | 本地规则合法 | bool | ✅ 有 |
| 10 | 需云复核 | bool | ✅ 有 |
| 11 | edge1 最早可用偏移 | min(avail)−now，/10 截 3 | ✅ 近似（greedy 用 busy+pending 计数） |
| 12 | edge1 占用比 | busy 数 / 槽位 | ✅ 近似（greedy 用 busy+pending） |
| 13–14 | edge2 同 11–12 | 同上 | 同上 |
| 15–16 | cloud 同 11–12 | 同上 | 同上 |
| 17 | episode 进度 | i / 1200 | ❌ greedy 无（但对单步决策无信息量） |
| 18 | episode 序号 mod10 | 占位特征 | ❌（无信息量，建议删） |

## 二、发现的信息差（关键）

### 缺口 1【严重】PPO 看不到任务到两边缘的距离因子 tf1/tf2
- **事实**：v3/v4 中 `transmit_time(task, layer)` 用 `tf1/tf2` 计算到 edge1/edge2 的传输时延；贪心 EPT 计算时**直接用了 tf1/tf2**（`_ept` 调用 `transmit_time`）。而 PPO 的 18 维 obs **不含 tf1/tf2**。
- **后果**：PPO 无法判断"这个任务离哪个边缘近"——动作里却要选 edge1/edge2。这是**动作所需信息缺失**，会系统性削弱 PPO 在"就近 vs 负载"取舍上的表现，**是"PPO 未超贪心"的一个与被评材料自报局限不同的、此前未识别的直接原因**。
- **修法**：obs 增加 2 维（tf1/2 归一化），observation_space 18→20；重训对照。

### 缺口 2【中】pending 队列长度未入 obs
- greedy EPT 用 `busy_n + len(pending)`；PPO 只看到 busy 计数与 min-avail（不含 pending 数）。min-avail 部分编码了排队（槽位何时释放），但排队中任务数不可见。
- **修法**：obs 增加 3 维 pending 归一化（各池 pending/槽位）；或作为 LoadView 受限实验的一部分统一处理。

### 缺口 3【低】episode 序号 mod10 维无信息量
- 建议删除或替换为"时段特征"（如到达强度形态系数）。

## 三、观测 v2 建议（供 A1 实现）

- 20~23 维：原 18 维 − 序号占位 + tf1 + tf2（+ 可选 pending 3 维）
- 配套：`LoadView`（delay_s/noise 包络）作用于负载类特征（11–16、pending），三臂实验时统一走同一 LoadView
- 版本记录：obs v2 重训 → 与 v4 对照（同种子同场景），观察"补 tf 信息"后 PPO 是否缩小与贪心的差距——**这一步本身就能部分回答信息差问题**

## 四、结论（对 A1 的影响）

A1 三臂试点前，必须先修缺口 1（tf 入 obs）：否则"PPO 输给贪心"里混入了"观测缺维"的工程缺陷，三臂结论会被这个 bug 污染。执行顺序调整为：
1. obs v2（加 tf1/2）→ 重训 v5 → 与 v4/greedy 对比（1 小时内）；
2. 再做三臂（完美信息贪心 / 受限贪心 / 受限 PPO）。


---

## 五、obs v2（19 维，2026-11-30 落地）

| # | 特征 | 来源/值域/归一化 |
|---|---|---|
| 1–3 | 任务类型 one-hot | alarm/inspection/qa |
| 4 | 数据量 | data_bytes/3e6（0.003~1.0） |
| 5 | 输入 token | input_tokens/1200（0.2~1.0） |
| 6 | 输出 token | output_tokens/800（0.04~1.0） |
| 7 | deadline | deadline/60（0.03~1.0） |
| 8 | 时延等级 | L1=1，L2=0 |
| 9 | 本地规则合法 | bool |
| 10 | 需云复核 | bool |
| 11 | edge1 最早可用偏移 | min(avail)−now，/10 截 3 |
| 12 | edge1 占用比 | busy 数/槽位 |
| 13–14 | edge2 同 11–12 | 同上 |
| 15–16 | cloud 同 11–12 | 同上 |
| 17 | **tf1 归一化** | (tf1−0.75)/0.5 裁剪 [0,1]（tf∈[0.75,1.25]） |
| 18 | **tf2 归一化** | 同上 |
| 19 | episode 进度 | i/1200 |

**变更**：+tf1、+tf2（v2）；删"episode 序号 mod10"占位维（无信息量）。
**信息对称性声明（回答终判二难）**：PPO 可见各池 busy 计数与 min-avail，**不可见 pending 队列长度**（贪心 EPT 用 busy+pending）；两者均可见任务属性（含 tf1/tf2，自 v2 起）。
**对照臂**：`mask_tf=True` 时第 17/18 维恒置 0.5（tf 信息被移除、结构与训练流程不变）——用于归因"补 tf 信息"与"结构变化"的贡献（v5 vs v5b）。
