# 多体可分性：论文公式对应实现

本程序对应 2026-11-25 版本论文 *Certifying Multipartite Separability via Gradient Descent*。从根目录打开 `00_开始.ipynb`，选择本项目原 `.venv/Scripts/python.exe` 对应的内核，按单元顺序运行即可。正式源码是可直接导入的 `.py`，不再需要从 notebook 生成隐藏的 Python 文件。

Notebook 和命令行共用 `run.py`。第 0 步用 `MODE="search"` 或 `MODE="fixed"` 选择一次搜索或一次单点计算，第 6 步执行，第 7 步展示第一次拟合的证书，第 8 步展示本次最佳下界和总时间。搜索不会再额外做一次初始单点拟合。更新后请重启 Notebook 内核，再从第 0 步运行。

## 文件顺序与使用方式

```text
00_开始.ipynb              按论文步骤运行的集成入口
run.py                    Notebook/命令行共用的配置、执行和计时入口
w_parameters.py           读取已测试的 W/FSEP 参数；不读取历史分解
w_study.py                保存计划并执行参数对比、独立复核及汇总
configs/w_recommended.json  各 N 的实测配置及来源记录
p0.py                     式(16)的解析 PPT 参考值，可用于选择试探可见度
separability/
    states/               GHZ、W、Dicke、开链 Cluster 各自的定义
    structures.py         式(1)：允许划分集合及其验证
    ensemble.py           式(2)、(4)—(13)：目标、分解、平均、损失
    symmetry.py           附录 A：轨道多项式、递推及稠密对照
    optimization.py       Section III：Adam 与可选 L-BFGS
    records.py            附录 B1：保存有限精度因子和权重
    intervals.py          向外舍入的区间基本运算
    certification.py      附录 B、式(14)：独立重构与残差认证
    workflow.py           固定点计算和有限预算可见度搜索
    metrics.py            式(16)—(18)：PPT 参考、GHZ 阈值、覆盖比例
docs/
    论文公式与代码对应.md   公式、函数和 notebook 步骤的对照说明
tests/                    数学身份、输入拒绝和流程检查
results/                  每次运行新建独立结果目录
reproducibility/          论文数据清单、旧证书复核、新计算和表格汇总
    historical/           原始报告、记录和冻结验证器，禁止修改
.venv/                    原计算环境；不提交到开源仓库
```

在 notebook 第 0 步更改 `MODE`、`STATE`、`N`、`EXCITATIONS`、`STRUCTURE`、`STRUCTURE_VALUE`、`K_SEEDS`、`P_TEST` 和优化预算。不同量子态的定义位于 `states/`，不同纠缠结构由 `structures.make_spec` 明确生成。代码标签为 0…N−1，对应论文的 1…N；q0 是计算基中最左侧的比特。

设 `P_TEST = "ppt"` 时，Notebook 按当前的 `STATE`、`N` 和 Dicke 态的 `EXCITATIONS` 计算首个试探点。也可填 `0.15` 或 `"0.15"`，在进入损失函数前统一转换为浮点数。命令行用 `python run.py --state Dicke --n 6 --excitations 2 --ppt` 选用 PPT 值，或用 `--p 0.02` 手动指定。

`K_SEEDS` 是对称平均前的请求种子数。多个划分采用均匀分配，实际项数为 `M * ceil(K_SEEDS/M)`，以 `model.k` 为准；这里 M 是明确保存的划分数。固定划分和完整的二可分凸包是不同结构，不要混用 `FIXED` 和 `BSEP`。

`symmetry='auto'` 对 GHZ/Cluster 使用局域 Pauli 稳定子平均；对 W/Dicke，只有完整置换平均保持允许划分集合时才使用轨道平均，否则采用恒等平均。显式请求不适用的平均会被拒绝，不会改变所认证的结构。

## W 态实测参数

Notebook 默认 `W_PROFILE="quality"`，适用于 W、FSEP、N=3–10。更改 N 后自动读取对应配置；第 0 步的具体参数仍可手动覆盖。`"economy"` 是实测省时配置，`None` 关闭实测配置。其他量子态和结构保持手动设置。

```powershell
.\.venv\Scripts\python.exe -B run.py --w-profile quality --n 10
.\.venv\Scripts\python.exe -B run.py --w-profile economy --n 10
.\.venv\Scripts\python.exe -B run.py --w-profile quality --n 5 --seed 43 --dry-run
```

`quality` 选择 seed=42 已测候选中的最高下界，另用 seed=43、44 检查波动；`economy` 选择 seed=42 下界距该值不超过 0.01% 的最快候选。二者都从 PPT 首点重新随机初始化，保留残差目标 `1e-9`。配置记录中的已测下界仅用于说明来源，不传给优化器。命令行显式参数覆盖配置；`--config` 与 `--w-profile` 二选一。省时配置若与质量配置不同，没有额外承诺三种子验证。

本轮只有 N=4、5 的 economy 与 quality 不同，其余 N 两者相同。

完整设置、计算时间、对照方法和观察见 [W 态参数实测与修改说明](docs/W态参数实测与修改说明.md)。这些是有限候选和有限随机种子的经验结果，不保证其他态、结构或所有随机种子的最优表现。默认命令行不加 `--w-profile` 时仍使用原手动设置。

## 计算和认证的分工

JAX 在 64 位模式下计算梯度，Optax 执行分阶段 Adam 和可选 L-BFGS。各 Adam 阶段从最佳有效参数重新开始，并重置矩状态和偏差修正计数。学习率、阶段长度、余弦调度、Adam epsilon 等是明确记录的实现设置；论文未指定的数值不作为论文事实。

保存分解后，NumPy 复核器读取有限二进制输入，用独立的向外舍入运算重新归一化并包围残差。**论文默认认证严格使用式(14)的通用常数 `sqrt(D*(D**2-1))`，不自动换成旧扩展程序中的更紧稳定子界。** 证书记录 `p_test`、残差上界、修正量上界、`certified_lower`、结构、对称性和源码哈希。

小的训练损失本身不是可分性证明；有效而较大的残差仍可能给出更保守的认证下界。认证失败、拟合失败或预算耗尽均不证明纠缠，也不产生边界上界。全二分 PPT 值在完全可分问题中给出解析上界，程序用浮点数表示，可用于选取试探点。独立证书仍由式(14)计算。Notebook 第 9 步也报告普通 SVD 数值供比较。

## 环境和检查

使用项目已有虚拟环境，保留 NumPy 1.26.3、SciPy 1.11.4、QuTiP 5.0.0a2，以及已测试的 JAX/JAXlib 0.5.3、Optax 0.2.8。核心拟合和认证只直接依赖 JAX、Optax、NumPy；SciPy 和 QuTiP 为现有项目兼容保留，不为装饰性一致而加入核心计算。Notebook/Jupyter 只负责交互入口。

在项目根目录可运行：

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

搜索按 Section III 步骤(6)执行：只有拟合达到 `RESIDUAL_GOAL` 且独立认证成功时，才提高试探点；否则重启，或向最佳认证下界取中点退让。有效下界无论拟合是否达标都可以保留。暂未解决的点只用于安排后续计算，不构成不可分上界。`MIN_STEP` 只控制选点：小幅退让时继续细化，达标后重新尝试较高的未解决点；它不再单独触发停止，也不保证真实阈值误差。搜索保留全部较高未解决点，以轮数、拟合次数预算或成功到达 p=1 结束。正数 `LBFGS_SCALE` 只用于 L-BFGS 数值求解，最佳参数和残差仍按原损失计算。

原先单点和搜索各有一套容差/尺度，现在第 0 步统一设置。保存的默认值沿用此前搜索设置 `RESIDUAL_GOAL=1e-9`、`LBFGS_SCALE=1e6`，所以选择 `fixed` 模式时也会使用这套设置；需要原单点预算时应显式改回 `1e-6` 和 `1.0`。

每次运行生成 `results/experiment_*/config.json` 和 `experiment.json`，其中包括实际模型、首点、最佳证书、源码哈希及总时间。总时间计入模型准备、首次 JIT、拟合、写盘和独立认证，不计模块导入、单元格之间等待及可选展示诊断。优化器、每点证书与选点决策也分别保存。Notebook 的 `SHOW_DIAGNOSTICS=False` 默认关闭初始范数/权重/损失显示，正式输入校验和独立认证始终执行。

命令行可完整指定设置，也可读取 Notebook 保存的配置：

```powershell
.\.venv\Scripts\python.exe -B run.py --w-profile quality --n 5
.\.venv\Scripts\python.exe -B run.py --mode fixed --state W --n 3 --structure FIXED --cut '[[0,2],[1]]' --p 0.15
.\.venv\Scripts\python.exe -B run.py --config 'results\experiment_实际目录\config.json'
```

`--adam-phases` 可给任意阶段列表；`--residual-goal`、`--restarts`、`--max-attempts`、`--step` 和 `--min-step` 对应 Notebook 参数。`--dry-run` 只解析配置与模型，不运行优化。

历史 `noise_v1` 证书用 `reproducibility/historical/` 中的冻结验证器复核；当前生成的 `paper_v1` 用当前验证器。两种格式和计算时间分开保存。复现清单包括 Table I、Table II 的 50 个配置、Tables III–V 和七个 Cluster 结构记录；无法唯一定位的三个结构行保留候选记录并标明歧义。操作见 [论文复核与重算说明](reproducibility/README.md)。当前源码不复制 Wu 的 SDP 求解流程，数学流程仍是本论文的 JAX 拟合与独立残差认证。

详细对应关系及适用范围见 [论文公式与代码对应](docs/论文公式与代码对应.md)。已有 `LICENSE` 与上游作者署名应保留；原上游许可不能代替新代码作者对发布许可和署名的确认。
