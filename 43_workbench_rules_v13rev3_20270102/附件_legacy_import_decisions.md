# 旧线导入决策登记

> 依据 AGENTS.md v1.3 §1.1：旧线（GitHub `thesis-v10-review`，唯一登记源仓库）每个后续 commit 的导入 / 拒绝 / 暂缓决定必须登记，被拒绝导入的提交同样登记。来源：GPT 审查 §三-1（P0）+ 负责人 2027-01-02 裁定。
> 对账区间：`32f73179..a994c68`（B0 → 对账时旧线 main HEAD），分支 `main`，共 17 个提交，全部线性（0 merge），逐条列出。对账状态见 `manifests/legacy_sync_status.yaml`。
> 分类依据：逐提交 `git diff --name-only <commit>^ <commit>` 路径分类；"触及受控代码"= 改动了 `v10.3F_implementation_20270102/sim/` 下文件。

| # | 完整 commit | 父提交 | 日期（+08） | 标题 | 改动文件分类 | 决定 | 映射 / 理由 |
|---|---|---|---|---|---|---|---|
| 1 | `d4dd632ac0deb20ee9a73430b13331755cfa8881` | `32f73179` | 01-02 11:57 | Add Day4-PERF minimal performance remediation technical proposal for review | 文档 1（34_ 方案） | 拒绝 | 仅方案文档；PERF 代码以 #2 为准 |
| 2 | `ebd9dec38592aabef94ef4493b4a53db5e9fcd67` | `d4dd632` | 01-02 12:17 | Day4-PERF: AppendOnlyOut and TaskPhysicalLedger with digest equivalence and negative tests | **sim 4**（`env.py`、`scenario_runner_v103f.py`、`tests/test_policy_fixture.py`、新增 `tests/test_day4b_perf_ledger.py`）+ 34_ 证据 8 + `SOURCE_MANIFEST_sha256.txt` 1 | **已导入** | → workbench `eb74a6e`（3 替换 + 1 新增；AST 等价 74/74；111 tests OK；golden PASS） |
| 3 | `a29aa636f12be6c665ddd2a27e49c4a330fc7537` | `ebd9dec` | 01-02 13:19 | Add Day4 independent acceptance report and baseline 32f73179 rerun evidence | 证据 5（34_） | 拒绝 | 验收报告/复跑证据，不含受控代码 |
| 4 | `e10e141dcf837c4a5f130a7fd31e475b138e3226` | `a29aa636` | 01-02 13:37 | Day4 WP5-A/B/C: evidence chain repair, pre-registered performance criteria and defect records | 证据/文档 17（35_） | 拒绝 | 证据链修复文档，不含受控代码 |
| 5 | `e7d71b4ec655688e7260239a77f0ffeb928e81ec` | `e10e141` | 01-02 13:47 | Day4 WP5 revision: commit-bound audit v3, mid-record probe, complexity redefinition and computable A-class criteria | 证据/文档 13（35_） | 拒绝 | 同上 |
| 6 | `8019b7d67cf8b06b15d0ff137a1295dbab0998c2` | `e7d71b4` | 01-02 13:48 | Normalize WP5 revision evidence to LF and refresh archive hash manifest | 证据 1（35_） | 拒绝 | LF 归一化与哈希刷新 |
| 7 | `aa7fdfe944f7bcde4319ba068b73db5d7ca462e1` | `8019b7d` | 01-02 13:53 | WP5 patch: v3-only audit criteria, binding fail-fast, C-05 and DEF-PERF status lock | 证据/文档 9（35_） | 拒绝 | 审计判据文档 |
| 8 | `c7788d8ce164e7ee7e495a70414ac6d093d2fa5e` | `aa7fdfe` | 01-02 14:04 | Add WP5-C1 DEF-PERF-01 design review package and negative test plan | 设计文档 10（36_） | 拒绝 | 设计审查包，不含受控代码 |
| 9 | `753645ba6ee7e21fa8b6a13f7b340deba0721697` | `c7788d8` | 01-02 14:13 | WP5-C1 DEF-PERF-01: add design review verdict (conditional pass, Q1-Q6 pending) | 设计文档 1（36_） | 拒绝 | 审查结论文档 |
| 10 | `2ada6b3eca8d4b3020e6c99c6049d1bd81d7c12a` | `753645b` | 01-02 14:22 | WP5-C1 DEF-PERF-01: add design supplement v2 (bounded chain walk, row snapshot, coverage matrix) | 设计文档 11（37_） | 拒绝 | 设计补充文档 |
| 11 | `94d5b3d03aa20c31aa51f42f54f9b648d2e85ab8` | `2ada6b3` | 01-02 14:33 | WP5-C1 DEF-PERF-01: implement sealed immutable-chain AppendOnlyOut and formal tests | **sim 3**（`env.py`、`tests/test_day4b_perf_ledger.py`、新增 `tests/test_day4b_append_only_integrity.py`）+ `SOURCE_MANIFEST_sha256.txt` 1 | **已导入** | → workbench `d1870b1`（2 替换 + 1 新增；AST 等价 75/75；126 tests OK；golden PASS；B1 pilot 逐字节一致） |
| 12 | `ad80c2f1e6bb1c00504fb0ebdb207938667a19b6` | `94d5b3d` | 01-02 14:36 | WP5-C1 DEF-PERF-01: add implementation evidence package and dev checks | 证据包 19（38_） | 拒绝 | 实施证据包；B1 代码内容已由 #11 导入覆盖 |
| 13 | `786ba41342ac77516bd73343e68ba34c31ff0930` | `ad80c2f` | 01-02 14:46 | WP5-C1: add isolated reverification evidence for steps 1-4 (WP5-D/B pending) | 证据 12（39_） | 拒绝 | 隔离复验证据 |
| 14 | `573d18f6248719973160c262514307e1a91d3d0a` | `786ba41` | 01-02 14:58 | Docs: declare thesis delivery scope and stop internal acceptance gate requests | 文档 2（40_ 论文交付 + README） | 拒绝 | 治理声明文档 |
| 15 | `60b293af9c275cd7dd266de98de5843610f6c46d` | `573d18f` | 01-02 15:01 | Docs: declare Day4 technical closure under thesis delivery scope | 文档 3（41_ + README） | 拒绝 | 治理声明文档 |
| 16 | `555e97e4a37fafc76daced73a1929ff10e3b7067` | `60b293a` | 01-02 19:41 | Add workbench structure & rules review package for GPT | 分发副本 3（40_workbench_structure_20270102） | 拒绝 | workbench 审查包分发副本（权威版在 workbench `reviews/`）；非受控代码；sim 树逐 blob 与 B1 相同（75/75） |
| 17 | `a994c6840a783cd7f148d1f58d572b8475872f98` | `555e97e` | 01-02 20:55 | Add workbench AGENTS v1.3 review package (rev2 b787a7c) | 分发副本 9（42_workbench_rules_v13_20270102） | 拒绝 | 第二轮审查包分发副本（权威版在 workbench `reviews/`）；非受控代码；sim 树逐 blob 与 B1 相同（75/75） |

## 已导入提交的逐文件映射

| 源 commit | workbench 导入 commit | 文件映射（源路径 → 目标路径，Δ = 改写类别） |
|---|---|---|
| `ebd9dec` | `eb74a6e` | `sim/env.py` → `src/sim/env.py`（替换；§1.1 三类机械转换）；`sim/scenario_runner_v103f.py` → `src/sim/scenario_runner_v103f.py`（替换）；`sim/tests/test_policy_fixture.py` → `src/sim/tests/test_policy_fixture.py`（替换）；`sim/tests/test_day4b_perf_ledger.py` → `src/sim/tests/test_day4b_perf_ledger.py`（新增）。逐文件 SHA 与改写行见 `pass1_rewrite_log_perf.csv`、等价报告 `pass1_equivalence_report_perf.txt` |
| `94d5b3d` | `d1870b1` | `sim/env.py` → `src/sim/env.py`（替换）；`sim/tests/test_day4b_perf_ledger.py` → `src/sim/tests/test_day4b_perf_ledger.py`（替换）；`sim/tests/test_day4b_append_only_integrity.py` → `src/sim/tests/test_day4b_append_only_integrity.py`（新增）。见 `pass1_rewrite_log_wp5c1.csv`、`pass1_equivalence_report_wp5c1.txt` |

## 规则备注

- 本表随旧线每次新提交持续追加；旧线 HEAD 对账状态见 `manifests/legacy_sync_status.yaml`。
- 水位字段口径（v1.3-rev3 澄清，见 `legacy-sync/2`）：`last_checked_repo_head` = 最近核对过的仓库 HEAD（含证据/分发提交）；`last_reconciled_code_head` = 最近完成代码对账的源提交（受控代码水位，仅受控代码提交推进）；`last_code_commit_imported` = 实际导入 workbench 的源提交（当前 94d5b3d → workbench d1870b1）。三者语义不复用、不得互相替代。
- 分发提交（distribution-only：仅新增编号审查/分发目录、未触及 sim）在本表逐条登记，决定=拒绝导入，理由=分发副本；不推进代码水位，仅在核对后刷新 `last_checked_repo_head`。该口径为暂定，待负责人裁定确认（依赖审计 D-1 仓库双重角色裁定）。
- 打包时预登记：上传本表所在审查包会产生一个分发提交（第 18 行，`43_` 目录），上传后于本表补登实际 commit 哈希。
- workbench 原生变更（`reviews/`、`docs/`、AGENTS 修订等）不经导入通道，由 workbench 自身 commit 管理。
- 旧线新增触及 `v10.3F_implementation_20270102/sim` 的提交，默认"暂缓"直至负责人裁定，不得静默略过。
- 2027-01-02 核验记录：`docs/migration/旧线HEAD身份与16提交对账核验_20270102.md`。
