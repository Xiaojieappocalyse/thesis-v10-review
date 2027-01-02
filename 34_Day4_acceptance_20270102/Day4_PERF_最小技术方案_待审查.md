# Day4-PERF 最小性能整改技术方案（待审查，未实施）

- 基准版本：`32f73179b1a08b7b3230c6ef0890d981b7864537`（GitHub `main` HEAD，manifest 97 条 0 mismatch）
- 状态：**方案待审查**；本轮未修改任何受控源码、测试、manifest 或证据文件，GitHub HEAD 未变
- 目标：仅解决 Day4 独立验收中唯一未通过项「性能与数据膨胀」，使 Day4 具备重新独立验收条件
- 不申请正式 GPU 训练，不启动 5,790 全规模实验，不自行宣布 Day4 通过或解除 NO-GO

## 1. 根因与实测基线

来自 `34_Day4最终验收_20270102/evidence/perf_measure_result.json`（隔离基准 commit 副本，N=1000，Greedy）：

| 指标 | 实测值 |
| --- | --- |
| `collect_events=False` / `True` 耗时 | 79.6659 s / 119.5227 s（审计净开销 39.86 s） |
| `collect_events=False` / `True` 峰值内存 | 0.904 MB / 155.211 MB |
| 单事件快照均值 / 最大 | 10,601.6 B / 21,845 B |
| `pools.*.out` 占快照比例 | 94.13%（N=10 时 19.08%，随 N 线性增长 → 总数据 O(n²)） |
| 全部事件快照合计 | 10.11 MB（3 份快照/事件，实际驻留约 30 MB JSON） |
| 单次 `tasks_physical_hash` / 完整快照 | 5.7986 ms / 5.6235 ms（占 103.11%，即哈希本身就是快照的主要成本） |

源码定位（均位于 `sim/scenario_runner_v103f.py`，基准 commit）：
- 第 129–130 行：每个快照把三个池的 `p.out` 全量展开为 `[[tid, layer, s, e], ...]`。
- 第 119 行：每次快照调用 `tasks_physical_hash(arrivals)` 全量重建 13 字段物理键列表并 JSON 序列化 + SHA256。
- 第 532/540/549/598 行：每事件 3 次快照（pre-policy、post-policy、post-action；异常路径额外 1 次），`collect_events=False` 时同样执行 3 次纯度快照。

关键结构事实（决定能否无损优化）：
1. `p.out` 仅由 `env.py:_Pool._start()` 追加（`self.out.append(...)`），无删除、无原地改写；`busy_time()` 与 `Simulator.run()` 仅迭代读取。已核对全量 `.out` 引用点，仅 6 处。
2. 策略只接收 `guard_decision()` 产出的不可变 `GuardedTask`/`GuardedPool` 快照，正常路径拿不到原始 `Task` 或 `_Pool` 引用。
3. `_canonical_json_sha256` 使用 `json.dumps(..., sort_keys=True, separators=(",", ":"))`，对有序列表的序列化等于逐元素序列化的逗号拼接，因此流式哈希可与原完整哈希**逐字节等价**。

## 2. 方案 A：pools.*.out 改为追加式流式账本（消除 O(n²) 数据膨胀）

### 做法
- 在 `env.py:_Pool` 内增加私有流式哈希状态：`self._out_hasher = hashlib.sha256(b"[")`、`self._out_count = 0`；在 `_start()` 中 `self.out.append(rec)` 之后立即按同一规范化格式 `append` 该条记录（约 8 行新增代码，`p.out` 本身保持 list 不变，所有既有消费者零改动）。
- 快照中把 `pools[layer]["out"]` 全量列表替换为：
  ```python
  "out_count": p._out_count,
  "out_sha256": p.out_digest(),   # O(1)：hasher.copy().update(b"]").hexdigest()
  ```
- `p.out_digest()` 与原 `_canonical_json_sha256([[...] for p.out])` **逐字节一致**（只读原型已验证：1,000 条 out 记录，`digest_bit_identical=true`）。

### 为什么没有降低纯度覆盖
- 增量哈希覆盖每一条 `out` 记录，追加、删改、乱序都会改变 `out_count` 或 `out_sha256`，与全量列表比较等价。
- 针对「共享闭包直接原地改写 `p.out[k]`」这一理论路径：将 `_Pool.out` 保持为普通 list 时，流式账本只反映 `_start` 写入值，不反映绕过 `_start` 的原地改写。为不降低覆盖，本方案同时把 `p.out` 收敛为**仅追加序列 `AppendOnlyOut`**（实现 `__len__`/`__iter__`/`__getitem__`/`append`，不提供 `__setitem__`，`append` 内原子更新流式哈希）。`busy_time()` 与 `out = local_out + [rec for p in pools for rec in p.out]` 继续可用。此时绕过账本的原地改写被数据结构直接拒绝，覆盖不低于现状；剩余仅 `__dict__`/`__code__` 改写，属已声明的 P1 非沙箱边界。
- 若审查线认为改动 `env.py` 越界，可退化为「仅在 snapshot 中按 `len(p.out)` 增量喂入新增后缀」，但需接受原地改写旧 out 记录不在快照中体现的边界收窄；**开发者推荐采用 `AppendOnlyOut`，不收窄语义**。

### 只读原型实测等效性
| 指标 | 结果 |
| --- | --- |
| 1,000 条 out 记录原快照字节 | 25,752 B |
| 账本快照字节（`out_count` + `out_sha256`，3 池） | 319 B（-98.76%） |
| 与原全量 digest 比对 | bit-identical |

## 3. 方案 B：任务物理哈希改为「缓存键 + 流式账本」（保持未来任务篡改检测）

### 做法
- 在 `run_policy_v103f()` 内建立一个**每次运行私有**的 `TaskPhysicalLedger(arrivals)`：
  - 初始化一次（O(n)）：缓存每个任务的 `_task_physical_key(t)` 元组，并以此构建与 `tasks_physical_hash(arrivals)` 逐字节等价的流式 SHA256 账本（仅约 8 ms，N=1000）。
  - 每次快照调用 `ledger.digest()`：对所有任务做**只比较不序列化**的键比对 `_task_physical_key(t) == cached_key[i]`；全部一致则直接返回缓存 digest（不执行 JSON dumps、不执行 SHA256）；一旦发现任一任务键变化，则重建受影响缓存与流式账本并返回新 digest。
- `runner_physical_state_snapshot()` 的 `tasks_physical_sha256` 字段仍保持与 `tasks_physical_hash(arrivals)` 逐字节一致，因此 `pre/post-policy/post-action` 的哈希值语义与 32f73179 完全连续。
- 额外消除一次重复计算：阶段 5（post-action）与阶段 3（post-policy）之间，runner 自身代码只执行 `local_out.append` / `p.offer()`，已核对不会写入任何 `Task` 物理字段；因此 post-action 快照可直接复用 post-policy 的 `tasks_physical_sha256`（每事件任务哈希计算由 3 次降为 2 次）。加一条针对性断言测试锁定该不变量。

### 为什么没有降低纯度覆盖
- 每次快照仍访问全部 `arrivals` 任务的全部 13 个物理字段并与运行起点基线逐字段比较；任何任务（含尚未处理任务）的 `deadline`、`cloud_net`、`data_bytes` 等物理字段在策略调用期间被共享闭包/引用修改，都会在**当前策略调用结束的 post-policy 检查**中被检出，且检出时机与错误信息（`policy mutated physical environment` / `policy='...'` / `task_id` / `stage=policy_call`）完全不变。
- 策略异常退出路径的 `try/except BaseException` + `_assert_policy_call_purity(..., cause=exc)` 完全不改。
- `collect_events=False` 时三阶段纯度检查完全不改，仍承受同等检测开销（仅常数降低）。

### 只读原型实测等效性（N=1000）
| 指标 | 原方案 | 缓存账本 | 收益 |
| --- | --- | --- | --- |
| 单次 `tasks_physical_hash` / 缓存比对 | 5.3975 ms | 2.6200 ms | 2.06× |
| digest 与原值 | — | bit-identical | 0 语义漂移 |
| 篡改 `tasks[999].deadline` | 检出 | 检出 `[999]` | 覆盖一致 |

叠加 post-action 复用后，每事件任务哈希成本由 `3 × 5.40 = 16.2 ms` 降至 `2 × 2.62 = 5.24 ms`（约 3.1×）。该比对仍为 O(n)，但完全消除了重复 JSON 序列化与大 payload SHA256；这是在不改写 `Task` 类、不引入写拦截、不收窄检测语义前提下的最小实现。**若审查线要求严格 O(1) 每次快照**，则需要给 `Task` 物理字段加写时脏标记（`__setattr__` 拦截）并改变 `Task` 类行为，属于更大范围改动，本方案不擅自采用。

## 4. 明确不改动清单

- `_assert_policy_call_purity()`、`policy_path_audit()` 六条比较规则、`_event_record()` 字段名与语义。
- `guard_decision()`、`TrustedPolicyRegistry`、`_tag_trusted_impl()`、`test_policy_fixture.py` 攻击夹具。
- 实验定义、任务生成、26D schema/hash、`final_mask`/`business_mask`/`physical_mask`、RNG 与配对逻辑。
- 5,790 实验配置与 NO-GO 结论。

## 5. 影响面与兼容性

- 快照结构变化：`pools[layer]` 下 `out` 列表 → `out_count` + `out_sha256`。已全量核对：受控源码与 101 项测试的快照消费者均按整个 snapshot 字典或哈希字段比较，无硬编码 `snapshot["pools"][...]["out"]`；仅 `perf_measure.py`（外部测量脚本）需同步更新口径。
- 新增代码量预估：`env.py` 约 25 行，`scenario_runner_v103f.py` 约 30 行，测试约 40 行；不新增模块、不改架构。

## 6. 实施后的验证计划（全部基于新 commit 的隔离副本）

1. 全量测试 `101 tests` + `check_v10_golden.py`（G1/G2/G3）。
2. 5 项 P0-2 针对性边界测试（A–E），重点确认异常退出篡改 + 异常链、纯异常传播、未来任务 `deadline` 篡改仍被阻断。
3. 新增 2 项针对性测试：`AppendOnlyOut` 拒绝原地改写旧记录；`post_action` 与 `post_policy` 任务哈希复用不变量。
4. 六类真实策略（static_rule / edf / greedy_ept / B3-2 / PPO / DQN）真实 E4/E4-neutral trace 的 `policy_path_audit` 与物理分歧负向探针。
5. 性能对照：N=10、100、1000，及更大规模 N=2000、3000（CPU），记录 `collect_events=True/False` 时间、峰值内存、单事件快照大小、`out` 账本大小、规模增长趋势；对照 32f73179 基线给出差值。
6. 更新 `SOURCE_MANIFEST_sha256.txt`、证据报告与日志；提交后逐条校验远端 blob 0 mismatch，供审查线独立复验。

## 7. 预估效果（待实测确认，不作为通过依据）

按只读原型数据推算，N=1000 时 `collect_events=True` 的审计净开销预计由 39.86 s 降至约 8–12 s，峰值内存由 155 MB 降至约 15–25 MB，单事件快照由 10.6 KB 降至约 0.6–0.8 KB 常量级，总事件快照数据转为 O(n) 增长。以上为估算，实际以整改后独立复测为准。

## 8. 待审查线确认的三点

1. 是否批准在 `env.py` 引入 `AppendOnlyOut`（约 25 行）以保证 `out` 纯度覆盖不收窄？
2. 是否批准快照字段 `pools.*.out` 改为 `out_count` + `out_sha256`（digest 与原全量列表逐字节等价）？
3. 是否批准 post-action 复用 post-policy 的 `tasks_physical_sha256`（以针对性不变量测试锁定）？

**确认后再实施；未获确认前保持 32f73179 不变，Day4 仍 4/5 未通过，5,790 继续 NO-GO。**
