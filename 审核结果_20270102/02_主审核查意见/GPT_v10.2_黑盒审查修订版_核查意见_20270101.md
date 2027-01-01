# GPT v10.2（黑盒审查修订版）· 主审核查意见（2027-01-01）

> 对象：`GPT_v10.2_黑盒审查修订版_20270101.md`（用户提供；原桌面 `研究提升计划_v10.2_黑盒审查修订版.md` 已移入本目录，桌面原文件已删除）。
> SHA256：`3bb4679a84ac67238644ac3bf5c0f20dbe228fdda63661e967a22cee8d333d3c`｜454 行
> 基准：v10 / 05 代码节选（`obs_view.py`、`obs_spec.md`、`gym_env.py`、`policies.py`）/ 02 官方基线 / 另三家结果。
> 一句话结论：**这一份确实扎实（尤其是 mask 分层、非法动作处理、busy_n 命名 bug、PolicyContext、A6 审查包、无行业专家时的可执行验收路径）；但有一个硬错误：它把观测改成 28 维，依据是旧的 `obs_spec` v2（19D）——当前实际代码是 `obs_view.py` 18b 的 18 维（已含 tf1/tf2、无 `cloud_review_required`），因此正确基线应是 27 维（18b + 9），不是 28 维。** 另外它仍未覆盖 HY/GLM 已指出的若干项（`_ept` 饱和、14 格定义、pilot 组成、训练配置细节、快速档定义、A2 偏离/盲判等）；可作为重要候选，但需先修 28D 错误并并集其他家修订。

---

## 1. 这份报告说了什么

- 版本：`研究提升计划 v10.2（黑盒审查修订版）`；状态：**设计审查通过（P0=0，P1=2，P2=3）**；“A1 证据表、28 维实现测试、可复核审查包和预注册哈希完成后，方可启动确认性实验”。
- 它的审查记录（§8）：
  - 第 1 轮：原 v10 不通过（P0=6，P1=4）——Holm 冲突、E4-neutral 维度、27D 计数错误、训练 mask 不完整、信息集契约不完整、专家签字硬门不可执行；
  - 第 2 轮：v10.1 不通过（P0=1，P1=2）——B3 预算 6 变体但正文 5 变体、busy_frac→busy_count 契约不够硬、C2/C3 if-then 需补齐；
  - 第 3 轮：v10.2 通过（P0=0，P1=2，P2=3），停止。
- 主要修订：
  - **把观测改成 28 维**（19D v2 + 9 新维）——见 §4.1 的核查；
  - `business_mask` / `physical_mask` / `final_mask` 分层；无可行节点不得静默解 mask，要记 `unserved/rejected` 终态；
  - 非法动作处理写死：DQN argmax 前 mask、replay next-state target 也 mask；PPO logits/entropy mask；规则策略只在 final_mask 内选；
  - `PolicyContext` 统一接口 + 字段访问 manifest；抓出 `_PoolView.busy_n()` 返回 `busy_frac` 的命名 bug，要求 `busy_count()`/`busy_frac()` 分离、`busy_frac × slots` 可逆并单测；
  - B3 六变体重新列清（ε 0.01/0.02/0.05、θ=2/4、θ=4 保守回退）并指定主变体 2/4；TOST 族=6、方向性族=6、三向/四向结果树；
  - H-P3 的 P95 替代门槛加了样本量条件（≥100 任务、20/30 seed 各≥5 任务、基线 P95 非零）；H-P1/H-P3 联合 Holm 42/28；H-PA 只 feasible-greedy 主读数、DQN5 仅描述；
  - A1 的“无电力行业专家”可执行验收（作者逐项对照原文 + 导师/计算机背景同行逻辑复核 + 不能确认的降为抽象假设；不把专家签字设为硬前置）；
  - §5.1 第 9 条 `review_bundle/` + `A6_source_manifest.csv`（相对路径、SHA256、大小、引用主张、是否交付审查者、未交付原因）闭合 DS P0-1；
  - C2/C3 if-then 补齐；交付 `PPO_negative_results.md`；`per_task` 增加 business_mask/physical_mask/final_mask/mask_reason。

---

## 2. 它抓对且值得采纳的点

| 点 | 核对 | 判断 |
|---|---|---|
| `_PoolView.busy_n()` 返回 `busy_frac` 的命名 bug | 我核 `05_代码关键节选.md` 的 `_PoolView.busy_n(): return self._feat.busy_frac` —— 属实；并 `busy_frac × slots` 可恢复 busy_count（固定 slot 时） | **成立 / 有价值的代码级发现** |
| 非法动作处理写成 DQN/PPO/规则三类 | 旧 `train_dqn.py:4` 写“DQN 不支持动作掩码”，`gym_env.py:110-112` 只返回 `[local_rule_ok, True, True, True]`；v10 只写 mask 没写训练/评估处理 → GPT 补 argmax/replay/PPO logits/entropy 全部 mask | **成立 / 重要**（与 HY 同向，GPT 更细） |
| 无可行节点不得静默解除 mask，记 `unserved/rejected` | v10 没写这一支；新实现需明确终态并计入违约/服务率 | **成立 / 建议采纳** |
| `PolicyContext` + 字段访问 manifest | v10 只写“信息对齐”测试，没有统一接口与字段审计；GPT 的写法使“同信息集”可审计 | **成立 / 建议采纳** |
| A6 审查包 `review_bundle` + `A6_source_manifest.csv` | 回应 DS round09 P0-1（外部资产/自定判法）；比单纯文字声明更可执行 | **成立**（实际打包仍执行期） |
| B3 六变体与主变体对齐 | GPT v10.2 把主变体定为变体 2（ε=0.02）与变体 4（θ=2，屏蔽 cloud 后 EPT 最小）——它自己 §3.5 第 4 条定义与主变体一致，**修好了 v10 的“θ=2 触发后改选 edge2 不在 6 变体内”问题**（但改法与 HY 的“统一改选 edge2”不同，见 §4.2） | **成立**（实现口径需与 HY 版本二选一） |
| A1 无专家可执行路径（自检+CS 同行复核） | 让本科生在无电力行业专家时能推进；但会降低主张上限：只能称“法规启发/抽象访问控制假设” | **合理但需用户决定**（见 §4.4） |

---

## 3. 核对数字与陈述

- 预算：GPT v10.2 的 5,460 / 1,260（840）/ 420 / 540 / 630（新增 540）/ 8,310（7,890）/ 8,220 / 7,800 与我方复算一致；`14格`、重载 3 格 (2.5,3)/(3.0,3)/(5.0,3) 与其 H-P 检验一致。
- 检验族：H-P1–P3 联合 42/28、H-PA=3、H-P4=3、TOST=6、方向性=6——与它表格一致。
- 它称“观察 28 维”且引 `obs_spec.md`；**但该依据与当前实际代码冲突**——见 §4.1。

---

## 4. 问题清单

### 4.1 **硬错误：28 维观测的基线用的是旧 `obs_spec` v2（19D），不是当前代码 `obs_view.py` 18b（18D）**

- GPT v10.2 §2.2 写：“旧 18D v4 不含 tf1/tf2；实际落地的 v2 为 19D，包含 tf1/tf2 并移除 episode 序号 mod10 占位维。保留该 19D 基础，再加 9 维 = 28 维”，并列出 28 维表（第 10 维 `cloud_review_required` 等）。
- 核对事实：
  - `obs_spec.md` 确实列了“v4 18D（无 tf1/tf2；第18=episode 序号 mod10）”与“v2 19D（第 10=需云复核、第17/18=tf1/tf2、第19=episode 进度）”；
  - **但当前实际代码是 `obs_view.py` 的 `OBS_VERSION="18b"`**（docstring：“观测特征唯一实现（v11 P0-1，18b）”）：`build_obs_vector()` 返回 **18 维**，且已包含 tf1/tf2（第16/17 维）与进度（第18维），**没有 `cloud_review_required`**；`gym_env.py` 的 `observation_space = Box(shape=(18,))`；
  - 在 `07_仿真原型_可行性验证/sim/` 中 `grep cloud_review_required` 命中 **0**；该字段在当前任务类/环境里不存在；
  - 因此 `obs_spec` 的 v2 19D 是旧设计/原型说明，不是当前 v11 实现。
- 结论：**应保留 v10 的 27 维基线（18b 18维 + pending 3 + grid_load one-hot 3 + fault 1 + cloud_allowed 1 + cross_zone 1 = 27），GPT 的 28 维是把已废弃的 `cloud_review_required` 重新算进来了。**
- 影响：若按 28 维冻结，观测 schema、所有新训练 checkpoint、单测（第27/28维）、E4-neutral 的“第27=1、第28=0”都要改；按现码无法直接实现 `cloud_review_required`（没有该任务字段/A1 来源）。
- 修法：把 GPT v10.2 的 §2.2、§2.3、§5.1/§5.2、§7 改回 **27 维**；E4-neutral 的 `cloud_allowed=1`、`cross_zone_delay_ratio=0` 改为第 26/27 维；如需 28 维，必须在 A1 定义 `cloud_review_required` 的来源并重做 schema/重训（不建议）。

### 4.2 还没覆盖的 HY/GLM 发现（需并集）

- **`_ept` 饱和区**：GPT v10.2 §2.5 仍写“固定 busy_count、改变 pending，断言 greedy 与 DQN/PPO 可区分”——但 `policies.py::_ept` 的 `active=min(4, busy+pending+1)` / `min(CLOUD_SLOTS, cloud_load+1)` 会饱和，greedy 在重载区不再区分更大队列；该测试在 pending 大时仍会失败。HY 的“学习侧信息集 ⊇ greedy、分段单测、饱和不对称入 limitation”未进去。
- **14 格/重载 3 格的单一事实来源**：GPT v10.2 只用“14格/重载3格”，全文未列 LOADS×BURSTS/HEAVY3（`protocol.py:25-28`）——HY 的第 2 轮 P0-1 仍成立。
- **Pilot 组成**：只写“最多 60 次，只查程序…”，没有场景/格/种子/轮次（GLM P1-4 仍成立；HY 给出 31–60，GLM 给出 61–80/81–100，需统一）。
- **训练配置 / 训练分布**：§6.1 只写“10 个 200k-step 模型，按既定配置”，没有 DQN/PPO 超参、训练分布 = E4、训练格 load 2.5/burst 3（GLM P1-5 仍成立）。
- **快速档定义**：§6.1 只写“可投入 <39 人日时切换快速降级”，没列砍哪些项/次数/人日（GLM P1-3 仍成立）。
- **A2 受控偏离声明**（移除 greedy-power 的说明）与 **换皮盲判/iPhone 对照**（官方 A1 要求）未写。
- **强主张门槛**：GPT v10.2 §0.3/§3.6 只写 H-P1+H-P3+H-PA；未把 A1 第 1–3 项（或“抽象假设声明”）作为前置；结合它 §1.5 的“无专家也允许抽象实验”，需要在 §0.3 写清“抽象假设下只能写法规启发/仿真敏感性，不写‘真实安全域绑定’”的降级话术。
- **GLM 的 27 维 × 7 场景语义表**仍未补：GPT v10.2 只有 28D 的字段表 + E4-neutral 27/28 维，没有 E0–E3 的 22–27 维全表；GLM 的 P0-1 仍成立（若按 27D 则 21–26 维等）。
- **B3 主变体口径与 HY 不同**：GPT v10.2 的主变体是“θ=2 屏蔽 cloud 后其余合法节点 EPT 最小”，HY 则把 θ 变体统一为“触发后固定改选 edge2”；两者都可执行，但必须二选一并统一到变体定义、TOST 族、结果树里。
- **命名冲突**：这份也叫 `v10.2`，和 HY 的 `v10.2` / Qwen 的 v10.1 / GLM v10.1 重名；建议叫 `GPT-v10.2` 或合并稿 `v10.3`。

### 4.3 它自己对 A1 的修改是“政策选择”

- 它取消“必须有电力业务专家签字”的硬前置，改为“作者逐项核对原文 + 导师/计算机背景同行逻辑复核 + 不确认处降为抽象假设 + limitation 声明”，并允许**无专家时进行法规启发的抽象访问控制实验**。
- 这比 GLM/HY 的“必须专家签字否则降级”更可执行（对本科生现实）；代价是主张上限低：只能写“法规启发/抽象访问控制假设”，不能写“复现真实电力安全分区/网络拓扑”。建议采纳这个方向，但要在 §0.3/§5.2 把“无专家就算抽象假设实验，不能进入强主张”的话术写死。

---

## 5. 与现有四家（Grok、Qwen、HY、GLM）的对比

| | 这份 GPT v10.2 | HY v10.2 | GLM5.3 v10.1 |
|---|---|---|---|
| 观测 | **28D（错：用旧 obs_spec 19D）** | 27D，且有 pending 饱和修正 | 27D（§2.3 全场景语义表） |
| 非法动作 | **很完整**（DQN argmax/replay mask、PPO logits/entropy mask、规则 final_mask） | 有（MaskableDQN/PPO） | 无 |
| busy/pending 单位 | **抓到 `_PoolView.busy_n()` 返回 busy_frac 的 bug** | 提到 busy+pending 饱和 | 无 |
| 场景语义表 | 无全表（仅 E4-neutral 27/28） | 部分注记 | **全 27×7 表（P0）** |
| A6 审查包 | **有 `review_bundle/A6_source_manifest.csv`** | 有 §0.5 哈希表 | 有 `external_assets/` |
| A1 专家门 | **改为无专家可执行路径（政策选择）** | 专家签字硬门 | 专家签字硬门 |
| 14 格 / pilot / 训练配置 / 快速档 | 缺 | 14 格+快速档/ pilot 31–60（口径冲突）/ 训练配置部分 | 14 格缺；pilot 61–80 / 训练配置 §2.7 / 快速档 7,260 |
| 盲判/iPhone、A2 偏离 | 缺 | 有 | 缺 |

**结论**：这份 GPT v10.2 是**很强的候选**（在“实现级合约/mask/PolicyContext/A6 审查包/无专家路径”上优于 HY/GLM），但它有一个**必须修的 28D 事实错误**；此外仍需并入 HY 的 `_ept` 饱和、14 格、B3 口径统一、A2 偏离/盲判，以及 GLM 的全场景语义表、训练配置、快速档、pilot 组成。**它不能直接当最终版；若修 28D 并与 HY/GLM 并集，可作为 v10.3 的主干候选。**

---

## 6. 下一步

1. 把这份 GPT v10.2 的 28D 改回 27D（第 26/27 维 = cloud_allowed/cross_zone；删 `cloud_review_required`），或明确为什么不采用当前 18b、要重建 28D（不建议）。
2. 以这份 GPT v10.2 的“实现级合约”为主，并集 HY 的 pending 饱和/14 格/A2 偏离/盲判/强主张 A1 前置 + GLM 的 27×7 语义表/训练配置/快速档/limitation 措辞，形成 v10.3 合并候选。
3. 统一：pilot 种子池（建议 GLM 61–80/81–100，60/轮×2=120 或保持 ≤60 需二选一）、快速档 7,260 vs 7,890、B3 主变体口径（GPT 的 θ=2 屏蔽 cloud vs HY 的 θ=2→edge2）、命名。
4. 之后可选送 DS/GLM 按 A1–A8 正式复核（送前落实 A6 审查包/外部资产）。

> 归档：`29_.../收到的审核结果/GPT_v10.2_黑盒审查修订版_20270101.md`；主审本意见同目录；已登记 `00_README.md`。
