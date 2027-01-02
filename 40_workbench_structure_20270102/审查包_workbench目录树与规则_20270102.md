# 审查包：workbench 目录树与工程规范

> 审查对象：`workbench/`（v10.3-F 后续正式研发与实验环境，迁移中）
> 审查执行方：GPT（本材料提交 GPT 审查；按我方规范，执行方 ≠ 验收责任方，审查结论需经负责人裁定后方可作为门禁依据）
> 材料制备：WorkBuddy，2027-01-02
> 树与规则版本：workbench git HEAD `fb05dfa`（AGENTS.md v1.2）；本包为该时刻 git 跟踪文件的快照说明
> 权威版本：workbench `reviews/20270102_workbench结构与规范_GPT/`；GitHub `thesis-v10-review` 上的副本仅为分发渠道

---

## 1. 审查任务与边界

请审查以下三方面，并给出逐条结论（通过 / 有条件通过 / 不通过 + 理由）：

1. **目录结构**：§3 的树是否与 §4 的规则自洽；是否存在职责混杂、证据与代码未分离、将来必然失控的目录。
2. **规则本身**：§4 的规则摘要有无内部矛盾、不可执行项、明显的治理漏洞（尤其是：单一活代码源、单向导入通道、冻结机制、切换门）。
3. **迁移治理**：基于 §2 的当前状态，现有"基线—导入—验收—切换门"链路是否存在可被绕过的环节。

**边界**：本包只含结构、规则与治理状态，不含算法正确性审查（DEF-PERF-01 已另行处理）；不要求逐行审代码。请勿把"代码能跑"表述为"科学结论已验证"。

## 2. 背景与当前状态

- **定位**：workbench 是 v10.3-F 后续正式开发与实验的唯一环境（负责人 2027-01-02 确认）。旧仓库只承担历史基线与证据库职责。切换门（§4.9）通过前，可引用正式产出仍以旧线 GitHub commit 为准。
- **基线**：B0 = GitHub `32f73179`（Day4 独立验收 4/5）；B1 = `ad80c2f`（含 PERF `ebd9dec` 与 WP5-C1 `94d5b3d`；按 Day4 技术收尾关闭记录如实标注——作者关闭、**非独立验收 PASS**，性能门禁 FAIL、5,790 NO-GO）。
- **已完成**：Phase 0 盘点 → 1a/1b 备份与恢复演练 → Phase 2 环境复现 → Phase 3 B0 平移（73/73 字节一致）→ Phase 4 pilot 逐字节比对 → 门控导入 PERF、WP5-C1（各重跑全量验收通过）→ 外部审查（有条件通过，D8 回锁已闭环、annotated tag 已打）。
- **未完成**：Phase 5 冻结机制（FROZEN.json + verify_frozen.py）；切换门 C1–C8 全部未签字；D5 远端未建（无异地备份）；D9 实验主机未定；行尾长期策略未定；Pass 2/3 未启动。
- **门禁**（截至本包制备）：DEF-PERF-01 待独立验收签署；DEF-PERF-02 阻塞；性能 FAIL；5,790 NO-GO；GPU 关闭；Day4 未按独立验收口径关闭。

## 3. 目录树（git HEAD `fb05dfa`，135 个受控文件）

```text
workbench/
├── AGENTS.md                        # 工程规范 v1.2（规则的唯一权威来源）
├── README.md                        # 定位/安装/测试/迁移进度
├── WORKBENCH_IMPLEMENTATION_PLAN.md # 任务书（阶段划分与顺序）
├── pyproject.toml                   # 包定义（src/sim 可安装）
├── requirements.lock                # 环境锁定（28/28 与旧线系统解释器一致）
├── .gitattributes                   # * -text（迁移窗口行尾策略）
├── .gitignore
├── src/
│   └── sim/                         # 唯一活代码源：B0 平铺镜像 + 门控导入（PERF、WP5-C1）
│       ├── __init__.py
│       ├── version.py               # 协议/构建身份唯一入口（§5.3）
│       ├── env.py …                 # 50 个 .py + obs schema/json + 4 个 run_*.sh + ukdale 数据
│       ├── calib/calib_v11.json     # 受控标定输入
│       └── tests/                   # 21 个测试文件 + golden（126 tests；Pass 2 才外移至 tests/）
├── tests/                           # 目标测试位置（unit/integration/regression/security；当前为空壳）
├── configs/                         # 目标配置位置（protocols/scenarios/training/evaluation；当前为空壳）
├── scripts/                         # 可复用 CLI 入口（当前为空）
├── experiments/
│   └── pilot/                       # 两轮 pilot run（README/config/command/checksums 进 git；logs/results 只登记 SHA）
├── models/                          # active/frozen/scratch（权重不进 git，manifests 登记引用+SHA）
├── manifests/                       # versions/datasets/models/releases 四个台账
├── docs/
│   ├── architecture/
│   ├── decisions/                   # D1–D11 决策记录
│   └── migration/                   # 迁移证据：基线决策、import 日志、等价报告、测试登记、EOL 普查、phase 报告、evidence/
├── reviews/                         # 审查材料区（§4.3；INDEX 台账 + 规则 README；本包所在）
└── tools/                           # 验证工具（导入、改写、等价校验、pilot、测试登记生成器）
```

## 4. 规则摘要（AGENTS.md v1.2；全文见附件 `AGENTS_v1.2_副本.md`）

### 4.1 定位与变更通道（§1.1）
- workbench 为唯一正式环境；旧仓库历史只读，Git 终态提交延后到切换日。
- 两工作区之间**只允许**"旧线 GitHub commit → workbench 导入提交"单向流动；整提交对应、`import_log.md` 登记、重跑全量验收；禁止从旧线工作区目录直接复制，禁止双向复制。

### 4.2 迁移三遍原则（§1.1）
- Pass 1 原样平移，允许差异仅四类：import/sys.path 机械改写、字符串模块标识加 `sim.` 前缀、入口脚本 ≤3 行路径根（逐行登记）、其余零差异；等价性用 AST 等价 + 输出逐字节一致证明，不引入数值容差。算法/指标/观测/动作/随机数逻辑的任何变化都不属于迁移。

### 4.3 行尾与环境（§1.1）
- 仓库级 `core.autocrlf=false` + `* -text`；行尾比较只能在 Git 对象层面进行；长期行尾策略是 C7 前置决策。
- 环境"复现而非升级"：venv 精确锁定旧线版本，`pip check` 干净；升级是切换后的独立项目。

### 4.4 目录与命名（§4、§5、§8）
- `src/` 唯一活代码源；测试按行为命名，不按日期/DayN；文件名禁止版本后缀与临时语义，禁止 `_v2`/`_new` 并存同职责模块。
- 三种身份分离：protocol（如 v10.3-F）/ revision、batch_id 等 / commit、tag；双锚点引用 `v10.3-F @ <commit>`。
- 里程碑才打 annotated tag：`freeze-<协议>-<YYYYMMDD>`，`versions.yaml` 强制登记；普通迭代不打 tag。
- run_id：`YYYYMMDD-HHMMSS_<protocol>_<suite>_<kind>[_<scenario>][_s<seed>]`；模型名：`{protocol}_{algo}_{suite}_s{seed}[_{step}].zip`。

### 4.5 审查材料区（§4.3）
- 全部审查材料只进 `reviews/`；一轮一个 `YYYYMMDD_主题[_署名]` 子目录；进柜即冻结（manifest_sha256.txt）；INDEX 强制登记，未登记轮次不得作为门禁依据。

### 4.6 实验运行（§6、§7）
- 数据集只读、ID+版本+SHA 登记；正式实验必须引用明确版本，禁止 `latest`。
- 每个 run 必须有 README/config.json/manifest.json/command.txt/logs/results/checksums.sha256；manifest 含 source_commit、git_dirty、环境、seed、输出 SHA。
- 正式确认性实验门槛：冻结 checkout 启动、git_dirty=false、矩阵经批准、运行期间不得改代码/配置/输入；pilot 不得自动转 confirmatory。

### 4.7 冻结机制（§9，**尚未实施**）
- 统一 `FROZEN.json`，两阶段提交避免自引用（C0 冻代码 → C1 冻清单 → annotated tag → releases.yaml 登记）；校验工具检查缺失/多出/内容/路径/SHA，工具本身须有测试。

### 4.8 质量门与停止条件（§10、§12、§13）
- 七级质量门；任何未通过门槛必须标未通过，禁止只报总数。
- 测试等价以 test_registry.csv 逐项为准（AST 生成 + runner -v 双向核对），"数量相同"不构成等价证据。
- 13 类必须停止并报告的情形（SHA 不一致、测试失败、证据身份不明等）；停止后只允许只读诊断。

### 4.9 切换门（§14）
C1 基线批准 / C2 SHA 全核验 / C3 测试登记 0 skip / C4 golden / C5 冻结 checkout 可运行 / C6 pilot 逐字节一致（白名单外）/ C7 环境+行尾终策+主机 / C8 恢复演练+异地备份。八项全过且负责人书面确认才切换；切换动作：旧仓库终态提交+tag、`07/sim` 转只读、workbench 首次正式冻结。

## 5. 已识别的开放问题（供审查参考，非审查结论）

| # | 事项 | 状态 |
|---|---|---|
| D5 | workbench 无 remote、无异地备份；C/D/E 同一块物理盘 | 待负责人建仓；C8 前置 |
| D9 | 正式实验主机未定（本机 Windows CPU torch 不能承担 GPU 训练） | 阻塞 C7 行尾终策与 lock 形式 |
| C1 | B0/B1 基线签字 | 待负责人书面确认 |
| Phase 5 | FROZEN.json + verify_frozen.py + preflight 未实施 | 切换前置 |
| 行尾终策 | 迁移窗口 `* -text` 是临时策略 | C7 前单独决策 |
| Pass 2/3 | 分包、测试外移、入口瘦身、配置外置 | 首次冻结后进行 |

## 6. 请重点回答的问题

1. §4.1 的单向导入通道 + §4.9 切换门，能否覆盖"旧线继续演化而 workbench 落后于旧线"的情形？是否存在可绕过导入登记的实操路径？
2. Pass 1 的"四类允许差异 + AST 等价 + 逐字节输出"是否足以支撑"行为等价"主张？还有哪些不在覆盖内的语义面（如 `__file__` 派生路径、git HEAD 读取）？
3. `reviews/` 的"一轮一柜 + INDEX 登记"能否防止旧仓库"审查材料无限增殖"的重演？规则有何漏洞？
4. 冻结机制（§4.7）尚未实施；在其实施前，现有 tag + versions.yaml 是否足以支撑"可引用基线"？风险在哪？
5. 目录树中 `src/sim/` 目前是 50 个模块的平铺（Pass 1 原样），Pass 2/3 才整理。推迟整理是否会造成"事实上的永久平铺"？切换门是否应加入结构门槛？
6. 门禁状态（性能 FAIL、5,790 NO-GO、GPU 关闭）与"切换后即可启动正式实验"之间，是否缺少一道显式的"科学就绪门"？

---

**附件**：`AGENTS_v1.2_副本.md`（规则全文，与 workbench HEAD `fb05dfa` 的 `AGENTS.md` 逐字节一致）
