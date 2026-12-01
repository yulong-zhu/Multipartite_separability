"""Read-only analysis of recorded runs; export vector figures and LaTeX prose."""
from copy import deepcopy
from decimal import Decimal, ROUND_FLOOR
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def floor_lower(value):
    return str(Decimal.from_float(float(value)).quantize(Decimal('0.000000000001'),rounding=ROUND_FLOOR))


def render_figures(root, study, output):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter
    rows={r['id']:r for p in (study/'cases').glob('*/result.json') for r in [read(p)]}
    paired={r['id']:r for p in (output/'cases').glob('*/result.json') for r in [read(p)]}
    assert len(paired)==6 and all(r['independently_reverified'] for r in paired.values())
    evidence=[]
    changes=[]
    for seed in (42,43,44):
        short=paired[f'N07_K016_adam_short_s{seed}']
        long=paired[f'N07_K016_adam_long_s{seed}']
        a,b=deepcopy(short['config']),deepcopy(long['config'])
        for cfg in (a,b):
            cfg.pop('output');cfg['fit'].pop('phases')
        assert a==b, 'Paired controls differ beyond Adam phase lengths'
        assert short['source_sha256']==long['source_sha256'], 'Paired numerical source mismatch'
        changes.append(dict(seed=seed,short_lower=short['certified_lower'],long_lower=long['certified_lower'],
            relative_percent=100*(long['certified_lower']/short['certified_lower']-1),
            short_seconds=short['elapsed_seconds'],long_seconds=long['elapsed_seconds']))
    screening=[r for r in rows.values() if r['stage']=='screening']
    assert len(screening)==24
    sfix=rows['N10_K064_fixed_baseline_s42'];lfix=rows['N10_K064_fixed_adam_long_s42']
    shi=rows['N10_K032_capacity_high_s42'];lhi=rows['N10_K064_high_s42']
    afix,bfix=deepcopy(sfix['config']),deepcopy(lfix['config'])
    for cfg in (afix,bfix):cfg.pop('output');cfg['fit'].pop('phases')
    assert afix==bfix
    ahi,bhi=deepcopy(shi['config']),deepcopy(lhi['config'])
    for cfg in (ahi,bhi):cfg.pop('output');cfg['model'].pop('k')
    assert ahi==bhi

    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],
        'mathtext.fontset':'stix','font.size':9,'axes.labelsize':9,'axes.titlesize':9,
        'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'axes.linewidth':.7,'lines.linewidth':1.2,'savefig.dpi':300})
    blue,orange,green,purple='#0072B2','#D55E00','#009E73','#8E44AD'
    files=[]

    def save(fig,stem):
        for ext in ('pdf','svg','png'):
            path=output/f'{stem}.{ext}'
            fig.savefig(path,bbox_inches='tight',pad_inches=.05)
            files.append(path.name)
        plt.close(fig)

    def panel(ax,label,title):
        ax.set_title(f'({label}) {title}',loc='left',pad=7)
        ax.grid(alpha=.18,linewidth=.5)

    fig,axes=plt.subplots(1,2,figsize=(7.1,2.65),layout='constrained')
    best={n:max(r['certified_lower'] for r in screening if r['n']==n) for n in range(3,11)}
    for k,color,marker in ((16,blue,'o'),(32,orange,'s'),(64,green,'^')):
        sample=sorted((r for r in screening if r['k']==k),key=lambda r:r['n'])
        ns=[r['n'] for r in sample]
        axes[0].plot(ns,[100*(best[r['n']]-r['certified_lower'])/best[r['n']] for r in sample],
                     marker=marker,markersize=4,color=color,label=fr'$K={k}$')
        axes[1].plot(ns,[r['elapsed_seconds'] for r in sample],marker=marker,markersize=4,color=color)
    panel(axes[0],'a','Certified-bound shortfall');panel(axes[1],'b','Computation cost')
    axes[0].set(xlabel=r'Number of qubits $N$',ylabel='Shortfall from best tested K (%)',ylim=(-.004,.135))
    axes[1].set(xlabel=r'Number of qubits $N$',ylabel='Complete computation time (s)',yscale='log')
    axes[0].legend(loc='upper left',frameon=False)
    for ax in axes:ax.set_xticks(range(3,11))
    save(fig,'fig_K_sensitivity')

    # Matched high profile: selected p and R, rather than an untested Hessian explanation.
    fig,(ax,cost)=plt.subplots(1,2,figsize=(7.1,2.65),layout='constrained')
    data=[shi,lhi]
    ax.plot([32,64],[r['certified_lower']*1e3 for r in data],'o-',color=blue,markersize=5,label=r'Certified $p_L$')
    ax.plot([32,64],[r['best_p_test']*1e3 for r in data],'s--',color=orange,markersize=5,markerfacecolor='white',label=r'Selected trial $p$')
    panel(ax,'a','W10: matched high profile')
    ax.set(xlabel=r'Ensemble size $K$',ylabel=r'Visibility ($\times 10^{-3}$)',xticks=[32,64])
    ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False));ax.legend(frameon=False,loc='upper right')
    mins=[r['elapsed_seconds']/60 for r in data]
    cost.bar([0,1],mins,width=.5,color=[blue,orange])
    cost.set(xticks=[0,1],xticklabels=['32','64'],xlabel=r'Ensemble size $K$',ylabel='Complete computation time (min)',ylim=(0,150))
    panel(cost,'b','Cost including first JIT')
    for x,value in enumerate(mins):cost.text(x,value+3,f'{value:.2f}',ha='center',fontsize=8)
    save(fig,'fig_W10_matched_K')

    fig,axes=plt.subplots(2,2,figsize=(7.1,5.7),layout='constrained')
    for seed,color,marker in ((42,blue,'o'),(43,orange,'s'),(44,green,'^')):
        data=[paired[f'N07_K016_adam_{kind}_s{seed}'] for kind in ('short','long')]
        axes[0,0].plot([0,1],[r['certified_lower']*1e2 for r in data],marker=marker,markersize=5,color=color,label=f'Seed {seed}')
        axes[0,1].plot([0,1],[r['elapsed_seconds'] for r in data],marker=marker,markersize=5,color=color)
    for ax in axes[0]:
        ax.set(xticks=[0,1],xticklabels=['300+300+150','1000+1000+500'],xlim=(-.15,1.15),xlabel='Adam phase-length caps')
    axes[0,0].set_ylabel(r'Certified $p_L$ ($\times10^{-2}$)')
    axes[0,0].yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    axes[0,0].legend(frameon=False,fontsize=7,loc='best')
    axes[0,1].set_ylabel('Complete computation time (s)')
    axes[0,1].set_ylim(bottom=0)
    panel(axes[0,0],'a','Paired full searches: N=7, K=16')
    panel(axes[0,1],'b','Same outer budgets, LB cap=600')
    for length,color,style,label in ((300,blue,'-','Short: T=300'),(1000,purple,'--','Long: T=1000')):
        t=np.arange(length+1)
        rate=.02+.98*.5*(1+np.cos(np.pi*t/length))
        axes[1,0].plot(t,rate,color=color,linestyle=style,label=label)
    axes[1,0].set(xlabel='Update index in first Adam phase',ylabel=r'Learning rate $\eta(t)/\eta_0$',ylim=(0,1.04))
    axes[1,0].legend(frameon=False,fontsize=7)
    panel(axes[1,0],'c','Changing the cap changes the schedule')
    for row,color,style,label in ((sfix,blue,'-','Short Adam'),(lfix,purple,'--','Long Adam')):
        exp=read(Path(row['directory'])/'experiment.json')
        hist=exp['first_attempt']['training']['history']
        assert len(hist)==4
        axes[1,1].semilogy(range(4),[h['residual'] for h in hist],marker='o',markersize=4,color=color,linestyle=style,label=label)
    axes[1,1].axhline(1e-9,color='gray',linestyle=':',linewidth=1,label=r'Goal $10^{-9}$')
    axes[1,1].set(xticks=range(4),xticklabels=['Adam 1','Adam 2','Adam 3','L-BFGS'],ylabel='Training residual at phase end',xlabel='Logged phase endpoint')
    axes[1,1].legend(frameon=False,fontsize=7,loc='lower left')
    panel(axes[1,1],'d','Fixed p: N=10, K=64, seed 42')
    save(fig,'fig_Adam_budget_control')

    selected=screening+[shi,lhi,sfix,lfix]+list(paired.values())
    for r in selected:
        path=Path(r['directory'])/'experiment.json'
        evidence.append(dict(case_id=r['id'],result_directory=r['directory'],mode=r['config']['mode'],
            config=r['config'],p_L=r['certified_lower'],p_test=r['best_p_test'],R_upper=r['best_residual_upper'],
            complete_seconds=r['elapsed_seconds'],adam_steps=r['adam_steps'],lbfgs_steps=r['lbfgs_steps'],
            best_record=r['best_record'],source_sha256=r['source_sha256'],
            experiment_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    snapshot=dict(scope='All 24 original screening cases, matched W10 high profiles, fixed-target Adam controls, and all six new paired N7 searches.',
        cases=evidence,paired_changes=changes,figures=files,
        limits='K sweep and W10 high comparison use one master seed per K. No significance claim. Paired control has three seeds; all outcomes shown. Different phase caps rescale cosine schedules and are not a trajectory prefix.')
    (output/'figure_data.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2),encoding='utf-8')
    with (output/'paired_budget_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(changes[0]));writer.writeheader();writer.writerows(changes)
    write_texts(root,output,changes,shi,lhi,sfix,lfix,screening)
    print('FIGURES',output,flush=True)


def write_texts(root,output,changes,shi,lhi,sfix,lfix,screening):
    count_down=sum(r['long_lower']<r['short_lower'] for r in changes)
    count_up=sum(r['long_lower']>r['short_lower'] for r in changes)
    cd=math.sqrt(1024*(1024**2-1))
    p_factor=lhi['best_p_test']/shi['best_p_test']
    r_factor=(1+cd*shi['best_residual_upper'])/(1+cd*lhi['best_residual_upper'])
    short_mid=statistics.median(r['short_lower'] for r in changes)
    long_mid=statistics.median(r['long_lower'] for r in changes)
    take=(f'The longer schedule gives a smaller certified bound for {count_down} of the three paired seeds and a larger bound for {count_up}; '
          f'the median changes from {floor_lower(short_mid)} to {floor_lower(long_mid)}. '
          'All paired outcomes are shown, without a claim of statistical significance.')
    caption_K=r'''\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{fig_K_sensitivity.pdf}
\caption{Finite-budget sensitivity to ensemble size for fully separable noisy W states. (a) Relative shortfall $100[p_{L,\max}(N)-p_L(N,K)]/p_{L,\max}(N)$, where $p_{L,\max}(N)$ is the largest lower bound among the three tested $K$ values at that $N$, not an exact separability threshold. (b) Complete computation time including model preparation, first JIT compilation, fitting, checkpoint saving and certification. All 24 runs use master seed 42, a PPT initial trial, Adam caps $(300,300,150)$, initial phase learning rates $(0.03,0.003,0.0003)$, L-BFGS cap 600, residual goal $10^{-9}$, 30 search rounds and at most 40 fits. The proposal resolution is $5\times10^{-4}p_{\mathrm{PPT}}$. Equal iteration caps do not mean equal wall time or equal initial physical decompositions when $K$ changes. Each point is one run; no seed-variability error bars are implied.}
\label{fig:K-sensitivity}
\end{figure*}
'''
    caption_budget=r'''\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{fig_Adam_budget_control.pdf}
\caption{Sensitivity to Adam phase lengths and the role of stopping rules. (a,b) Six fresh full searches for $N=7$, $K=16$, pairing master seeds 42, 43 and 44 between caps $(300,300,150)$ and $(1000,1000,500)$. Both settings use the same PPT start, L-BFGS cap 600, residual goal $10^{-9}$, proposal resolution $10^{-5}p_{\mathrm{PPT}}$, 30 rounds and at most 40 fits. Only the Adam phase lengths change; the cosine schedule is correspondingly rescaled. Each line joins two runs with the same seed, not consecutive iterates. All three pairs are displayed. (c) The first-phase learning-rate schedules, showing that changing the phase length changes earlier updates. (d) A separate fixed-target diagnostic for $N=10$, $K=64$, seed 42 and $p=0.0013779602440555647$. Points are logged phase-end training residuals; lines are guides to the eye, not per-iteration trajectories. The longer Adam schedule has a smaller residual before L-BFGS. With the stopping condition checked every 50 updates, the short- and long-Adam refinements terminate after 350 and 250 L-BFGS updates, respectively, with different residuals below the goal. This fixed-target diagnostic is not a threshold search.}
\label{fig:Adam-budget-control}
\end{figure*}
'''
    caption_W=r'''\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{fig_W10_matched_K.pdf}
\caption{A matched high-budget comparison for the fully separable noisy ten-qubit W state, using master seed 42. (a) The selected trial visibility and its certified lower bound for $K=32$ and 64. (b) Complete computation time. Both configurations use Adam caps $(1000,1000,500)$, L-BFGS cap 1200, residual goal $10^{-9}$, a PPT initial trial, proposal resolution $10^{-6}p_{\mathrm{PPT}}$, 30 rounds and at most 40 fits. The $K=32$ run was an adaptive follow-up to the initial $K=64$ run. These are single-run comparisons at different parameter dimensions, not a multi-seed estimate of a universal advantage of $K=32$.}
\label{fig:W10-matched-K}
\end{figure*}
'''
    prose=r'''\subsection{Sensitivity to ensemble size and optimization budget}
The expressive capacity of the ansatz and its performance under a finite numerical budget are distinct. In exact arithmetic, a $K$-term ensemble can be embedded in a $2K$-term ensemble by duplicating every seed and splitting its weight. For a fixed target visibility, the globally minimized fitting loss therefore cannot increase under this embedding. This inclusion does not imply monotonicity of the loss attained by independent, finite-budget optimization runs. Increasing $K$ changes the parameter dimension, initialization and computational cost, while the subsequent visibility proposals depend on the fitting and certification outcomes.

Figure~\ref{fig:K-sensitivity} reports all tested ensemble sizes under identical iteration caps. The resulting lower bounds are not monotonically ordered by $K$, despite the larger cost of larger ensembles. In the matched ten-qubit comparison, $K=64$ has a slightly smaller certified residual at its selected trial than $K=32$, but its selected trial visibility is also smaller. The lower final certificate is thus associated with the trial found by the search, rather than a larger residual at that selected point. These observations do not identify a particular local minimum or establish an intrinsic disadvantage of larger ensembles.

For the unrounded correction, the dependence on the selected trial $p$ and certified residual bound $R$ is
\[
 \widetilde p_L=\frac{p}{1+C_D R},\qquad C_D=\sqrt{D(D^2-1)},
\]
followed by downward rounding in the verifier. A smaller residual at a different, smaller trial need not produce a larger lower bound.

Increasing an iteration cap must also be distinguished from extending an unchanged trajectory. Along one fixed-target trajectory that retains the best iterate, the best recorded fitting loss is nonincreasing. Similarly, retaining the maximum valid certificate makes the running certified lower bound nondecreasing within a search. By contrast, the phasewise cosine schedule used here is
\[
 \eta_T(t)=\eta_0\left[0.02+\frac{0.98}{2}\left(1+\cos\frac{\pi t}{T}\right)\right],\quad 0\leq t\leq T.
\]
Changing $T$ changes earlier updates; the longer schedule is not a prefix-preserving continuation of the shorter one. It also changes the point passed to L-BFGS and, through accuracy-based stopping, the later trial proposals. In the fixed-target diagnostic in Fig.~\ref{fig:Adam-budget-control}(d), longer Adam training improves the pre-L-BFGS residual. Nevertheless, the two refinements stop at different residuals below the same goal, yielding slightly different final certificates. This is compatible with retaining the best iterate and does not demonstrate that extra iterations degrade an unchanged optimization trajectory.

'''+take+r'''
The paired study is a finite sensitivity test, not a guarantee of the optimality or seed-independent ranking of either configuration. Iteration caps, stopping tolerances, proposal settings, actual work and complete timings should therefore be reported together.
'''
    (output/'figures_for_paper.tex').write_text('% Requires graphicx. Put the figure PDFs beside the main manuscript or add their directory to \\graphicspath.\n'+caption_K+'\n'+caption_budget+'\n% Optional detailed W10 comparison; omit if space is limited.\n'+caption_W,encoding='utf-8')
    (output/'discussion_for_paper.tex').write_text(prose,encoding='utf-8')
    example=r'''\documentclass[10pt]{article}
\usepackage[a4paper,margin=20mm]{geometry}
\usepackage{amsmath,graphicx}
\title{Ensemble Size and Optimization Budget}
\author{}
\date{}
\begin{document}
\maketitle
\input{discussion_for_paper.tex}
\input{figures_for_paper.tex}
\end{document}
'''
    (output/'standalone_example.tex').write_text(example,encoding='utf-8')
    lines=['# 参数敏感性：解释、作图与论文使用（2026-12-01）','',
        '建议主文使用 fig_K_sensitivity.pdf 和 fig_Adam_budget_control.pdf；fig_W10_matched_K.pdf 可放补充材料。均提供矢量PDF、可编辑SVG和300dpi PNG。图中的点都来自保存记录；没有插值生成实验数据。','',
        '## 1. 大 K 为什么可能更慢、所得下界更低','',
        'K32的每个种子复制一份、各权重减半，就得到同一精确状态的K64表示。因此理论表达能力不会下降，固定p时的全局最小拟合损失也不会变大。但程序只运行有限的局部优化和自适应选点；更大的参数空间、不同初态和更高的每步成本，不保证在同样迭代上限内获得更好的结果。','',
        '局部极小、平坦方向或条件数变化可以是候选机制，但本实验没有测量Hessian或证明卡在某个局部极小。因此不要把这些写成已经确证的原因。相同主seed在不同K下并非相同初始物理分解；相同迭代上限也并非相同计算时间。','',
        '| N10高预算 | 选中试探p | 独立残差上界R | 认证下界（向下截取） | 秒 |',
        '|---|---:|---:|---:|---:|']
    for r in (shi,lhi):lines.append(f"| K={r['k']} | {r['best_p_test']:.16g} | {r['best_residual_upper']:.8g} | {floor_lower(r['certified_lower'])} | {r['elapsed_seconds']:.2f} |")
    lines += ['',f'K64的残差更小，但选中的p也更小。忽略最终向下舍入时，pL64/pL32 = (p64/p32) × [(1+CD R32)/(1+CD R64)] ≈ {p_factor:.12f} × {r_factor:.12f}。这里较低的试探p抵消了残差修正的微小优势。不能把这一记录解释成“K64最佳点的拟合更差”。','',
        '## 2. 更多迭代为什么未必提高独立完整搜索结果','',
        '必须区分两种情形：同一固定p、同一学习率日程、同一优化器状态的轨迹追加迭代，并保留历史最佳损失，最佳损失应不增加；同一次搜索保留历史最佳证书，其最大下界也不下降。重新运行一个更长阶段日程，则可能从第一阶段的早期更新起就走另一条路，不属于简单追加。','',
        '本程序每阶段按T做余弦衰减：η/η0=0.02+0.98(1+cos(πt/T))/2。改变T会改变原来前300步的学习率，之后还会改变L-BFGS初态、停止位置和自适应试探点。官方公式：[Optax cosine schedule](https://optax.readthedocs.io/en/latest/api/generated/optax.schedules.cosine_decay_schedule.html)。本地安装的Optax 0.2.8源码已核对。','',
        'N10固定p的例子尤其不能解读为“Adam越算越差”：短Adam后的训练残差约6.67e-5，长Adam后约7.37e-6，长Adam实际上更好。接入L-BFGS后，程序每50步检查一次停止条件；短/长分别在350/250步后的检查中满足同一个1e-9目标并停止，停止时的残差却分别约5.62e-10和7.18e-10。日志不能确定分块内部首次达标的迭代编号。最终证书有微小反向差异，这主要说明精度门槛允许不同的达标残差；没有证据证明长Adam更容易进入更差局部极小。','',
        '## 3. 新补的完整搜索配对对照','',
        '此前N7的high与resolution_fine同时改变Adam、L-BFGS和min_step，不能作为仅迭代数的对照。本次在计算前固定协议，重新运行6次：N7、K16、种子42/43/44；只把Adam阶段上限由300+300+150改为1000+1000+500，其余均同一配置。L-BFGS上限600，残差目标1e-9，min_step=1e-5×PPT，30轮/40次拟合。从PPT首点开始，六次均使用新的随机初始化；同一seed在相同模型下配对。顺序预定为42短-长、43长-短、44短-长。','',
        '| seed | 短Adam下界 | 长Adam下界 | 长相对短变化 | 短/长秒数 |','|---|---:|---:|---:|---:|']
    for r in changes:lines.append(f"| {r['seed']} | {floor_lower(r['short_lower'])} | {floor_lower(r['long_lower'])} | {r['relative_percent']:+.6f}% | {r['short_seconds']:.2f} / {r['long_seconds']:.2f} |")
    lines += ['',f'实际结果：{count_down}组长预算下界更低、{count_up}组更高；中位数短={floor_lower(short_mid)}，长={floor_lower(long_mid)}。全部配对都显示，不挑选支持原说法的seed。三对样本不支持统计显著性或普遍单调性结论。', '',
        '## 4. 图应该怎样读','',
        '- 图1(a)画相对本轮三个K中最好下界的损失，不是相对真实可分阈值的误差。图1(b)画完整耗时。24个原筛选点均使用seed42；目前不是每个K都有三种子，不要把不同K的单次曲线当均值或误差带。',
        '- 图2(a,b)为本次新做的三对完整搜索，显示全部seed的下界和时间；曲线连接两次独立运行，不是迭代过程。',
        '- 图2(c)为代码规定的学习率函数示意，不是实验收敛数据。图2(d)仅用已保存的四个阶段端点；不能将这些点包装成每一步的收敛曲线。下两幅属于机制说明，特别是(d)的N10固定p与上方N7完整搜索不同。',
        '- 精细纵轴用点线图表示微小差异，避免截断柱状图夸大效果。所有限额与目标在图注中交代。', '',
        '## 5. 论文措辞与复现','',
        '推荐标题：Sensitivity to ensemble size and optimization budget。位置可放数值结果末尾；它说明有限预算下的效率和可复现性，不是关于可分集合的新定理。建议用“does not guarantee an improved certificate in a finite independent search”，不要用“more iterations worsen convergence”。',
        'figures_for_paper.tex 给出三幅图的英文图注与插图环境；discussion_for_paper.tex 给出可加入正文的英文讨论。数学来源仍沿用原文引用，不自动新增文献编号。学习率日程需在实现设置中如实说明。', '',
        '图像PDF放到主tex相同目录或设置graphicspath后，导入图环境；使用graphicx宏包。也可只用前两幅，把W10详细对照放补充材料。', '',
        '复画：在项目根目录执行 `python paper_parameter_sensitivity.py --render --output results/paper_parameter_sensitivity_20261201_a`。重复配对计算请用新的output目录并加 `--run-controls`；旧目录只续跑尚未完成项。', '',
        '可核查材料：plan.json为运行前协议；cases/含六份新运行的完整记录和独立证书；figure_data.json给出所有使用数据的配置、路径、源码和实验文件SHA256；paired_budget_results.csv提供完整配对结果。', '']
    (output/'论文图说明.md').write_text('\n'.join(lines),encoding='utf-8')
