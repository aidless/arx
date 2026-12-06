# arx 五问审计（2026-12-04）

口径同 `scripts/five_questions.py prompt --project arx`。每条给采纳/不采纳 + 理由 + 命令 + 输出 +
path:line；没跑到的地方写明原因。

基线（实测）：

```
$ nice -n 10 timeout 400 python3 -m pytest -q           # exit 0，全绿（374 passed，README:12 自述）
$ python3 -m arx.cli --help                             # exit 0，子命令 run/resume/audit/verify-ledger/anchor/replay/theory/doctor
$ for f in examples/0*.py; do python3 $f; done          # 6/6 exit 0
$ python3 eval/run_cases.py                             # 20/20 cases passed，exit 0
$ python3 -m unittest demo/test_demo.py -v              # 见 CI，本机未跑（非本轮重点）
```

`examples/01_quick_run.py` → `examples/_out/01_quick_run/healthy/ledger.jsonl`（51,014 B，39 records），
随后 `verify-ledger` → `chain valid: True / records: 39 / merkle root: 5b22ce969d10062c…`，`anchor`、
`verify-ledger --anchor`（`anchor check: ok`）、`replay`（`replayed 11 scheduler decisions; all match`）、
`doctor` 全部 exit 0。**主路径没有「测试绿但真跑崩」**：这一步是本项目的真实优点。

## Q1 性能×100

**结论：函数级 >100× 可达（实测 665×），整条 audit 管线只有 2.4×；「整个项目快 100×」不采纳。**

基线：`examples/02_audit_a_leaderboard.py` 墙钟 **1.96 s**（其中 `import arx.audit.auditor` 0.565 s）。
cProfile（同一 example，8.499 s 含 profiler 开销，看占比）：

```
   ncalls  tottime  cumtime  function
    10618    1.308    3.513  numpy/lib/_arraysetops_impl.py:350(_unique1d)
       30    0.529    5.095  arx/audit/floor.py:29(column_majority)
        1    0.434    0.695  arx/audit/power.py:56(paired_diff_se)
```

`column_majority`（`src/arx/audit/floor.py:29-66`）逐列做 `np.unique`：30 次调用内部 10,618 次
`unique`，全是 Python 列循环。把同一语义改成整矩阵 one-hot 计数（K=最大标签+1，`argmax` 取最小
标签 = 现有 tie-break，空列保持 −1），实测：

```
column_majority x30 (800列×5生成器):
  baseline 3.891s   one-hot 0.006s   speedup 665.7x   same=True
```

等价性用 200 个随机矩阵 × 4 种 `tie_break`（None/0/1/2，含全 −1 列与越界 tie_break）逐元素比对
`np.array_equal`，全部一致。端到端：`example02 wall with one-hot majority: 0.83 s`（1.96 → 0.83 = **2.4×**）。
两个数字都是本机实的（脚本 `/tmp/arx_opt.py`，不进仓库）。

**采纳**：把 `column_majority` 换成向量化实现（约 20 行，语义由 200×4 等价测试钉住）。
**不采纳**：宣称整条管线 100×——剩余 0.83 s 已在 `run_cases`/bootstrap/import 上摊平，且
`paired_diff_se` 的 2000 次 bootstrap（`power.py:56`）是统计设计的一部分，砍掉换解析近似会改结论，
属「换更弱基线凑指标」。

## Q2 删掉一半代码保留功能

**结论：不采纳。8,510 行源码按功能面已经是最小集，删不出「一半」。**

实测扫描（`python3` + AST，只在 `src/arx` 内）：

```
files=64  top-level functions=547  src 行数 8510
"模块从未被 import" 初筛 5 个：arx.writer / arx.scheduler.context / arx.scheduler.actions /
arx.scheduler.budget / arx.audit.goodhart —— 逐一核实全是假阳性：
  src/arx/cli.py:73/98            from .writer import write_report
  src/arx/scheduler/actions.py:43 from .context import SchedulerContext
  src/arx/scheduler/context.py:22 from .budget import Budget
  src/arx/scheduler/__init__.py:3/18/19 转出 actions/budget/context
  src/arx/agent.py:41             from .audit.goodhart import GoodhartMonitor
```

「源码内从未被裸名引用」的顶层函数/类 20 个，抽查全部是对外 API（`audit_item_sets`、`external_gold_floor`、
`make_goodhart_gym_env`、`SignedLedger` 等，`src/arx/audit/__init__.py:83-85` 等 `__all__` 导出，
tests 直接按名调用）。即：没有可删的死代码；任何「删一半」只能靠砍 audit/sequential/theory/longterm/
literature/rl 六块功能之一或砍测试，按题面约束作废。

## Q3 找出所有边界与漏洞

### 3.1 单 cluster 时 MDE 塌成 0（采纳，统计有效性 bug）

题面关怀的正是「用看似严谨的统计门放行」。`cluster_bootstrap_mde` 在全部 items 同属一个 cluster 时，
每次重采样拿到的都是同一批比较，SE 塌成 0：

```
$ python3 -c "...from arx.audit.power import paired_diff_se, cluster_bootstrap_mde..."
paired_diff_se([1,0,1],[0,0,1],clusters=[7,7,7]) = 5.552503422540543e-17
cluster_bootstrap_mde([1,0,1],[0,0,1],clusters=[7,7,7]) = 1.5555811512111249e-16
```

即「无限分辨率」。`src/arx/audit/power.py:56-108` 的 docstring 自己写明「按 cluster 重采样才对，
item 级会低估 SE」，但代码没有 `len(unique(clusters)) < 2` 的保护；`mde_from_se` 又有显式的
`if se == 0.0: return 0.0`（`power.py:41-42`），把退化直接翻译成「MDE=0」。

对称地，`power_at_effect(0.1, 0.0, 10)` 对同一个 se=0 抛 `ValueError: se must be positive`
（`power.py:46` 一带）——同一份零方差，一个函数当「无噪声」、另一个当「不可能」，语义不一致。

修法（~6 行 + 1 测试）：`paired_diff_se` 在 `len(set(clusters)) < 2` 或 blast 后 `std == 0` 时抛
`ValueError("cluster SE undefined with a single cluster")`；`cluster_bootstrap_mde` 透传；补测试
`tests/test_power.py` 单 cluster 必须 raise。**本轮未改**（改公共 API 的异常语义要先确认调用方；
审计不动代码）。

### 3.2 两系统 per-item 完全相同时 verdict=READABLE（不采纳改代码，采纳写进文档）

```
audit_leaderboard(votes, {"sysA":1.0,"sysB":1.0},
                  per_item_scores={"sysA":np.ones(10),"sysB":np.ones(10)})
→ READABLE  mde=0.0  margin=0.1333
```

`_resolve_mde`（`src/arx/audit/auditor.py:331-339`）在这一情形拿到 MDE=0 → 阈值退到
`delta_declared=0.02`。判定本身说的是「leader 高于地板且 margin 可分辨」，不是「sysA 与 sysB 可分辨」，
所以不构成错判；但 `mde=0.0` 会让读者误读为「零噪声」。采纳：在 `AuditReport.mde` 的 docstring/README
说明「MDE 是 top-2 配对差的分辨率；零方差样本会得到 0，必须结合 margin 读」。

### 3.3 已在文档写明、无需改的边界（实测正常）

- 全 abstain：`audit_leaderboard(np.full((4,10),-1), {"s":0.9})` → `UNDECIDABLE ['floor_degenerate']`。
- 2 个生成器 → `FLOOR_DEGENERATE`（`auditor.py:150-158`，README 表格也这么写）。
- 单生成器 → `SINGLE_GENERATOR`；演员重叠/分母不一致 → `UNDECIDABLE`（`auditor.py:124-146`）。
- `binomial_se(1.0, 0)` → `ValueError: n must be positive`；`z_for_confidence(0/1)` → ValueError。
- `column_majority` 的 `tie_break=9`（标签只有 {0,1}）→ `[0 1]`（回退最小标签，不崩）。
- ledger 篡改：`verify-ledger` 有哈希链 + Merkle root + anchor 三段，`replay` 复放 11 个调度决策。

## Q4 假设无限时间，重审方案

按收益排序，3 项采纳：

1. **audit 热路径向量化 + 噪声地板缓存**（`floor.py:29`）：one-hot 已证 665×（Q1）。再进一步：`loo_floor`
   现有 O(m) 次 `column_majority`，每次整矩阵重算；可一次算好「去掉 g 的多数票」的差量（每列只有一票被改），
   从 O(m·K·n) 降到 O(K·n + m·n)。验收：`example02 < 0.5 s`，`eval/run_cases.py` 20/20 + pytest 374 全绿。
2. **统计门补「不可估计」语义**（Q3.1）：凡 SE/方差为零或 cluster 数 <2，一律走
   `UNDECIDABLE`/`ValueError`，绝不给 0。验收：新增 3 条反证测试（单 cluster、全同配对、n=1 每项），
   且 `run_cases` 的 20 条不受影响。
3. **把「门」从 CI 收回到可失败门**：`pr-checks.yml` 现只跑 `compileall`（见 Q5）。应让 PR 只跑
   `pytest -x -q` + `ruff check`（约 30 s），或者干脆删掉该 workflow 让 ci.yml 独占，避免「绿灯但没测」的假象。

**不采纳**：引入 numpy/scipy 之外的统计依赖（`scipy.stats` 的 bootstrap 会改校准证据链）、
把 ledger 换成 SQLite（哈希链+纯文本是卖点，加速不是瓶颈）。

## Q5 顶级工程师打磨一遍

1. **PR 门是打印机（实证）**：`.github/workflows/pr-checks.yml` 全文只有 4 步：checkout、setup-python
   **3.11**、`# ci-hardening v2-desoft`、`python -m compileall -q .`。没有测试、没有 ruff。
   而 `pyproject.toml:10` 是 `requires-python = ">=3.12"`，`pyproject.toml:36` `target-version = "py312"`。
   即：PR 上唯一会变红的只有语法错误；行为回归全部压到 `ci.yml` 的 push/pull_request 上（它确实有
   `pytest tests/ -v`、`ruff`、6 个 examples、audit CLI 全链路），所以不是「全裸」，但这份 workflow
   本身零信息量，且版本与项目声明不符（本机无 3.11，无法验证它是否真能在 3.11 编译，属未测）。
   采纳：合并进 ci.yml，或至少改成 `python -m pytest tests -q`。
2. **`mde_from_se` 的零方差语义**（Q3.1）：与 `power_at_effect` 不一致，读者会当成「没有不确定性」。
3. **`column_majority` 的 665× 优化未落地**：纯 Python 列循环在 800 列时占 audit 时间 ~60%（Q1 profile）。
4. **README 的测试数 374 与 `grep -c "def test_" tests/*.py`=362**：差 12 来自 parametrize 展开，
   但 README 没写口径；建议写「374 passed（含 parametrize 展开）」，否则下一个人复算会以为漂移。
5. **`docs/ledger.md`/`README:281` 的 374 与实测一致**（本轮实跑全绿），此项只是口径说明，非缺陷。

## 本轮新增待办

- [ ] P0：`src/arx/audit/floor.py:29-66` 向量化 `column_majority`（等价性 200×4 已验），落代码+测试。（未做）
- [ ] P0：`src/arx/audit/power.py:56` 单 cluster / 零方差守卫 + 3 条反证测试。（未做）
- [ ] P1：`pr-checks.yml` 换成 `pytest -x -q` + `ruff check`（或合并进 ci.yml）。（未做）
- [ ] P2：README 测试数注明「含 parametrize」；`AuditReport.mde` 文档说明零方差时的读法。（未做）
- [ ] P2：`loo_floor` 差量重算（Q4-2），目标 example02 < 0.5 s。（未做）
