# WP5-C1：`Task.tid` 生命周期核查记录（2027-01-02，只读）

目的：回应独立审查对 Q3 的前置要求——确认受控运行期间 `Task.tid` 是否存在 append 后写入路径；并说明设计 v2 已进一步消除对 `Task.tid` 生命周期的依赖。本文件只读核查，不修改受控源码。

## 1. 核查基线

- 审查基线：`753645ba6ee7e21fa8b6a13f7b340deba0721697`
- 受控源码（Git blob，LF 字节 sha256）：
  - `v10.3F_implementation_20270102/sim/generator.py` = `805b0f8d7ea4a16cf1e823651c55fbfc06043aa4166dfc99ebfc7d7bc8fbeb07`
  - `v10.3F_implementation_20270102/sim/scenario_runner_v103f.py` = `ab9f982c6d08f53557cfc3c1cad2eeb3a1bb9bd351c9709e7f964b16e247d67d`
  - `v10.3F_implementation_20270102/sim/env.py` = `89d6e36cc9c498bda34f61255268adf9654ebc799955625615e73f30ad181ce4`
  - `v10.3F_implementation_20270102/sim/tests/test_policy_fixture.py` = `cce93d0d8eedf7c085bc14e1bf123a3925f6f4c81f4d30439bd5c6f06a1adf32`
- 方法：`git grep`/`git show` 对远端受控目录静态检索；不是动态污点分析，不构成对任意外部代码注入的证明。

## 2. 检索结果

### 2.1 对 `Task.tid` 的写入

检索模式（在 `origin/main` 受控目录 `v10.3F_implementation_20270102/sim` 内）：

- `\.tid[[:space:]]*=` → **0 命中**
- `setattr\([^,]+,.*tid` → **0 命中**
- `__dict__\[.*tid` → **0 命中**
- `tid[[:space:]]*=` → 仅命中：
  - `generator.py:176` `_make(..., tid=tid, ...)` 构造 `Task` 的参数；
  - `generator.py:247`、`generator.py:316` 生成器局部整数计数器 `tid = 0`（随后 `tid += 1`），不是 `Task` 属性赋值；
  - 其余为测试中 `Task(tid=...)` 构造。

### 2.2 构造与持有方式

- `sim/generator.py` 中 `Task` 为普通 **可变** `@dataclass`（非 `frozen=True`），`tid` 无 `__slots__`/只读约束；
- `_make()` 每次新建 `Task`；`generate()` 返回任务列表后，在受控运行代码中未发现任务对象池、复用、重置或把同一 Task 重新赋 tid 的路径；
- `policy_context.py:223` 通过 `int(task.tid)` 将 tid 复制进冻结的 `GuardedTask` 快照，只读；
- `sim/tests/test_policy_fixture.py` 唯一动态写入为
  `setattr(task, field, value)`（第 136 行），其字段白名单为第 115 行
  `FUTURE_TASK_PHYSICAL_FIELDS = frozenset({"cloud_net", "deadline", "data_bytes"})`，**不含 `tid`**；
  受控测试现有调用只传 `field="deadline"`；若传 `"tid"` 会被 `ValueError` 拒绝。
- `scenario_runner_v103f.py::_task_key` 的第一个字段即 `t.tid`，因此任何运行时 tid 变化会被
  策略纯度快照（`runner_physical_state_snapshot`）与 `TaskPhysicalLedger.digest()` 捕获。

## 3. 结论与残余风险

1. **当前受控源码与受控测试夹具中，无 append 后改写 `Task.tid` 的路径**；现有测试夹具显式白名单排除 `tid`。
2. 但 `Task` 是可变形参 dataclass，外部/未来代码仍可 `task.tid = ...`；仅靠静态检索不能证明“永不发生”；
   审查将该风险列为 Q3 暂缓理由成立。
3. 因此设计 v2 采取**不依赖该假设**的方案：每个 `AppendOnlyOut` 节点保存 append 时的规范化 `row` 快照；
   `out_count`/`out_digest`/`__iter__`/`__getitem__`/`busy_time`/`verify_full` 的完整性判断**不再读取活 `Task.tid`**。
   这样即使未来发生 `Task.tid` 改写，也不会导致摘要变化或审计假阳性；历史行仍保持 append 时语义（与旧 `__rows` 一致）。
4. 残余行为差异：旧 `_verify_integrity()` 尾校验会从 `record[0].tid` 现场推导 tail；若末条 `Task.tid` 在 append 后被改写，旧实现抛 `history tail tampered`，v2 不抛且保持原摘要。该差异须在实施 commit message、测试注释与兼容性记录中显式登记，等待审查线在 Q3 裁定中确认。
5. 原型 v2 测试 `test_task_tid_mutation_after_append_is_not_integrity_failure` 验证：改写全部 `task.tid` 后 `out_digest`/`out_count`/`len`/`busy_time`/`snapshot_like`/`verify_full` 均正常且摘要不变；迭代返回的 record 中 Task 引用可见新 tid（与旧 list 消费者行为一致）。
