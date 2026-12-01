# 论文数据复核与新计算

这里把三个操作分开：**核查原始文件、重新验证已有证书、用当前程序重新计算**。不会把旧文件里的 `verified` 字样当成本次验证，也不会用今天的运行时间替换论文 Table VI 的历史时间。

请在 `Multipartite_separability` 根目录运行以下命令，使用原有 `.venv`。所有输出进入 `results/paper_*` 下的新目录。`historical/` 中的原始文件与冻结验证器禁止修改。

## 1. 核查原始材料

```powershell
.\.venv\Scripts\python.exe -B -m reproducibility audit
```

`manifest.json` 锁定当前论文的 SHA256，保存了 83 份历史计算记录，每份包含原 `search.json` 与选出的最优 NPZ，另含原报告、扫描计划、全部组合表及原验证器。这里的 83 不是独立随机种子数。

| 论文内容 | 清单范围 |
| --- | --- |
| Table I | 12 个 N=4–6 全可分条目；W5 对应先前明确核对的 0.047076423197… 记录 |
| Table II、VI、Fig. 1 | 同一批 50 个配置，N=7/8/9/10 分别为 12/24/8/6，选出 16 个最大历史下界 |
| Tables III–V | 11 个结构条目，对应 14 份符合论文显示位数的候选记录 |
| Cluster 结构结果 | 7 份具有原 SHA256 的独立证书，均不做对称平均 |

Table II 的 N9 GHZ 只采用 `91cbd637aa0d` 清单中的两组 K32/K64、L1200；其原清单指向 `bcb67d436c24` 历史目录中的相应记录。不会使用另一个六组扫描中更高的结果。

Table I 除 W5 外，按相应本地报告的最大下界恢复行来源。论文只打印较少位数，因此这是一份明确说明规则的来源重建，不冒充作者当时保存的逐行映射。

以下三个结构行有多个历史运行都符合论文向下截断的显示位数，暂不任意选一份：

- `IV_N4_GHZ_KPART3`
- `V_N5_GHZ_HPROD2`
- `V_N5_GHZ_HPROD3`

它们的 `selected_record` 保持 `null`，`records` 列出各候选 ID。对应证书仍可逐个复核、重跑。只有确认原表使用哪份记录后，才应填写唯一映射。历史原始日志含当时的路径字符串，它们仅用于追溯；实际读取使用当前包内的相对路径。

## 2. 重新验证已有证书，不运行优化

```powershell
.\.venv\Scripts\python.exe -B -m reproducibility verify --record I_N5_W
.\.venv\Scripts\python.exe -B -m reproducibility verify --table "Cluster structures"
```

此命令先核对 NPZ 和冻结验证器的 SHA256，然后在独立子进程中调用原 NumPy 验证器。`noise_v1` 使用冻结的 `historical/verifier/`，不会交给当前 `paper_v1` 读取器。新生成的证书继续使用主程序当前验证器。

若复算的已认证噪声上界 `q` 不大于原记录值，才报告 `reverified`；否则明确报告 `changed_or_invalid`，保留新的完整结果。噪声越大对应可见度越小，比较方向不可颠倒。重新验证的耗时是本次测量，不用于替换 Table VI。

每个子进程默认最多 3600 秒，可用 `--timeout` 修改。大系统完整复核可能耗时；不指定条目或表时不会隐式执行全部复核。

## 3. 用当前程序重新计算

先导出 W5 的完整配置，不启动优化：

```powershell
.\.venv\Scripts\python.exe -B -m reproducibility rerun --record I_N5_W
```

加 `--execute` 才通过根目录 `run.py` 的 `run_experiment(config)` 启动计算，与 Notebook 使用同一入口：

```powershell
.\.venv\Scripts\python.exe -B -m reproducibility rerun --record I_N5_W --execute
.\.venv\Scripts\python.exe -B -m reproducibility rerun --record I_N5_W --p-test ppt --execute
```

默认恢复原记录的态、结构、K、主 seed、Adam 阶段、L-BFGS 预算、残差目标、重启和总预算。原记录中的 `noise_start=q` 显式转换为 `p_test=1-q`。`--p-test ppt` 会把该初值更换为 PPT 试探点，并明确写进新的配置，绝不静默修改历史输入。

这些是**当前算法的重跑**，不是旧搜索轨迹的逐位重演。当前搜索按论文步骤 (6) 决策，初始步长显式设置为 0.01；当前主 seed 到拟合初值的映射也与旧程序不同。因此同预算不保证返回同一个下界。原下界只用于结果比较，不作为训练目标或强制证书值。

先做 W5、W6 和一个小结构例子的运行检查，再用明确的 ID 或 `--table II --execute` 开始长计算。每个结果保留完整配置、实际试探点、拟合与验证记录、最佳 NPZ 和总时间。

## 4. 汇总论文原结果和新结果

```powershell
.\.venv\Scripts\python.exe -B -m reproducibility summarize
.\.venv\Scripts\python.exe -B -m reproducibility summarize --plot
```

输出 `paper_rows_historical.csv` 及 `figure1_tableII_tableVI_historical.csv`。Table II 按声明的扫描范围选最大下界，Fig. 1 为该下界除以相应态的 PPT 参考，Table VI 使用相同原记录的选择运行、复核和全扫描时间。PPT 比值不解释为优化准确率或成功概率。`--plot` 用已安装的 Matplotlib 生成科学图的 PDF 和 PNG；这是可选绘图依赖，不参与拟合或证书。

新计算完成后，用其输出的 `rerun.json` 单独汇总：

```powershell
.\.venv\Scripts\python.exe -B -m reproducibility summarize --rerun-index "results\paper_rerun_实际目录\rerun.json"
```

这只产生 `current_reruns.csv`。新的数值和新时间不会混入历史表。所有结果都只声明有限预算得到的认证下界，不声明搜索达到了真正可分阈值。
