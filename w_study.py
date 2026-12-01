"""W-state FSEP parameter study, with saved plans and independently certified runs.

Stages: screening (K), refinement (historical-size budgets), diagnostics
(one setting at a time at N=4,7,10), capacity_check (adaptive W10 K comparison),
stability (two additional master seeds). Every full search starts from PPT with
fresh random factors. Fixed-point controls use an interior point selected from
this study. No historical checkpoint or lower bound is supplied to the optimizer.
Use the project's original venv.
"""
import argparse
import csv
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid
from decimal import Decimal, ROUND_FLOOR

ROOT = Path(__file__).resolve().parent
STAGES = ('screening', 'refinement', 'diagnostics', 'capacity_check', 'stability')


def display_lower(value):
    """Shorten certified endpoints downward, never round a displayed bound up."""
    return str(Decimal.from_float(float(value)).quantize(Decimal('0.000000000001'), rounding=ROUND_FLOOR))


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def config_for(n, k, seed=42):
    from p0 import ppt_upper_bound
    p = ppt_upper_bound(n, 'W')
    return dict(mode='search', seed=seed, model=dict(n=n, state='W', structure='FSEP',
        k=k, symmetry='orbit'), trial=dict(p_test='ppt'),
        fit=dict(phases=[[.03,300],[.003,300],[.0003,150]], lbfgs_steps=600,
                 residual_goal=1e-9, adam_epsilon=1e-14, cosine_decay=True,
                 chunk_size=50, lbfgs_scale=1e6),
        search=dict(step=.1*p, min_step=5e-4*p, max_trials=30, max_attempts=40, restarts=2))


def completed(study):
    rows=[]
    for path in sorted((study/'cases').glob('*/result.json')):
        row=json.loads(path.read_text(encoding='utf-8'))
        if row.get('status')=='completed': rows.append(row)
    return rows


def case(name, config, stage):
    return dict(id=f"N{config['model']['n']:02d}_K{config['model']['k']:03d}_{name}_s{config['seed']}",
                stage=stage, variant=name, config=config)


def build_plan(stage, study, sizes):
    if stage=='screening':
        return [case('medium', config_for(n,k), stage) for n in sizes for k in (16,32,64)]
    if stage=='capacity_check':
        if 10 not in sizes:return []
        config=config_for(10,32)
        config['fit']['phases']=[[.03,1000],[.003,1000],[.0003,500]]
        config['fit']['lbfgs_steps']=1200
        config['search']['min_step']/=500
        return [case('capacity_high',config,stage)]
    rows=completed(study)
    plan=[]
    for n in sizes:
        candidates=[r for r in rows if r['n']==n and r['stage']=='screening']
        if len(candidates)!=3:
            raise ValueError(f'Finish all three screening K values for N={n} first')
        best=max(candidates,key=lambda r:r['certified_lower'])
        config=deepcopy(best['config'])
        config.pop('output',None)
        if stage=='refinement':
            config['fit']['phases']=[[.03,1000],[.003,1000],[.0003,500]]
            config['fit']['lbfgs_steps']=1200
            # A refined profile changes both optimization budget and proposal
            # resolution; diagnostics below separate their effects.
            config['search']['min_step']/=500
            plan.append(case('high',config,stage))
            if n==10:
                # Replay the user's earlier parameter settings with the repaired
                # search only, to distinguish policy repair from larger budgets.
                original=config_for(10,48)
                original['fit']['phases']=[[.03,120],[.003,120]]
                original['fit']['lbfgs_steps']=200
                original['search']['step']=.01
                original['search']['min_step']=1e-6
                plan.append(case('original_short_v2',original,stage))
        elif stage=='diagnostics':
            if n not in (4,7,10): continue
            # Fixed-point optimizer controls use a new, interior point derived
            # from THIS study. They are not new threshold searches and are never
            # candidates for the final recommended search profile.
            fixed=deepcopy(config);fixed['mode']='fixed'
            fixed['trial']['p_test']=.95*best['certified_lower']
            plan.append(case('fixed_baseline',fixed,stage))
            changes={
                'adam_long':('fit','phases',[[.03,1000],[.003,1000],[.0003,500]]),
                'lbfgs_long':('fit','lbfgs_steps',1200),
                'goal_1e8':('fit','residual_goal',1e-8),
                'goal_1e10':('fit','residual_goal',1e-10),
                'lbfgs_scale1':('fit','lbfgs_scale',1.0),
                'restart1':('search','restarts',1),
                'constant_lr':('fit','cosine_decay',False),
                'resolution_fine':('search','min_step',config['search']['min_step']/50),
            }
            for label,(section,key,value) in changes.items():
                changed=deepcopy(fixed if section=='fit' else config)
                changed[section][key]=value
                plan.append(case(('fixed_' if section=='fit' else '')+label,changed,stage))
        elif stage=='stability':
            # Freeze the choice made at master seed 42, then evaluate held-out seeds.
            candidates=[r for r in rows if r['n']==n and r['seed']==42 and r['config']['mode']=='search'
                        and r['config']['fit']['residual_goal']==1e-9]
            winner=max(candidates,key=lambda r:r['certified_lower'])
            config=deepcopy(winner['config']);config.pop('output',None)
            for seed in (43,44):
                config['seed']=seed
                plan.append(case(winner['variant'],deepcopy(config),stage))
    return plan


def worker(job_path):
    job=json.loads(Path(job_path).read_text(encoding='utf-8'))
    from run import run_experiment
    from separability.certification import certify
    from p0 import ppt_upper_bound
    started=time.perf_counter()
    result=run_experiment(job['config'], verbose=True)
    fresh=certify(result['best_record']) if result['best_record'] else None
    if fresh is None or fresh['certified_lower']!=result['certified_lower']:
        raise ArithmeticError('Independent best-checkpoint recheck failed')
    history=result['workflow']['history'] if result['mode']=='search' else [result['first_attempt']]
    fit_history=[h for row in history for h in row['training']['history']]
    row=dict(status='completed', id=job['id'], stage=job['stage'], variant=job['variant'],
        config=job['config'], config_sha256=job['config_sha256'], n=job['config']['model']['n'],
        k=job['config']['model']['k'], seed=job['config']['seed'],
        certified_lower=result['certified_lower'], ppt=ppt_upper_bound(job['config']['model']['n'],'W'),
        elapsed_seconds=result['elapsed_seconds'], worker_seconds=time.perf_counter()-started,
        trials=result['workflow'].get('trials_completed',1), attempts=result['workflow'].get('attempts',1),
        fit_successes=sum(r['training']['fitting_accuracy_reached'] for r in history),
        adam_steps=sum(h['steps'] for h in fit_history if h['optimizer']=='Adam'),
        lbfgs_steps=sum(h['steps'] for h in fit_history if h['optimizer']=='L-BFGS'),
        stop_reason=result['workflow'].get('stop_reason','fixed-point fit completed'), best_record=result['best_record'],
        best_residual_upper=fresh['residual_frobenius_upper'], correction_upper=fresh['correction_upper'],
        best_p_test=fresh['p_test'], independently_reverified=True,
        directory=result['directory'], source_sha256=result['source_sha256'])
    write(Path(job_path).with_name('result.json'),row)


def run_stage(study,stage,sizes):
    if stage=='stability' and 10 in sizes:
        # Adaptive follow-up: the initial high-budget W10 winner used K=64 and
        # over two hours. Check K=32 under the exact same high profile before
        # choosing which configuration receives the two held-out-seed runs.
        run_stage(study,'capacity_check',[10])
    plan_path=study/(stage+'_plan.json')
    if plan_path.exists():
        plan=json.loads(plan_path.read_text(encoding='utf-8'))['cases']
    else:
        plan=build_plan(stage,study,sizes)
        write(plan_path,dict(stage=stage, cases=plan, selection_rule='Best seed-42 screening K for refinement and diagnostics; best tested seed-42 configuration at residual_goal=1e-9 for held-out seeds 43 and 44.',
            comparison='Finite candidate study, not global optimization of all hyperparameters; same physical task, PPT start and outer budgets; fresh process per case.'))
    for index,job in enumerate(plan,1):
        directory=study/'cases'/job['id']
        directory.mkdir(parents=True,exist_ok=True)
        job=deepcopy(job)
        job['config']['output']=str(directory)
        job['config_sha256']=digest(job['config'])
        result_path=directory/'result.json'
        if result_path.exists():
            old=json.loads(result_path.read_text(encoding='utf-8'))
            if old['config_sha256']!=job['config_sha256']:
                raise ValueError('Existing case configuration differs: '+job['id'])
            continue
        job_path=directory/'job.json';write(job_path,job)
        write(study/'progress.json',dict(status='running',stage=stage,case=job['id'],index=index,total=len(plan),
            started_local=datetime.now().isoformat()))
        print(f'[{stage} {index}/{len(plan)}] START {job["id"]}',flush=True)
        with (directory/'console.log').open('a',encoding='utf-8') as log:
            process=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--worker',str(job_path)],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
        if process.returncode:
            write(study/'progress.json',dict(status='failed',stage=stage,case=job['id'],returncode=process.returncode))
            raise RuntimeError('Case failed; preserved console.log: '+job['id'])
        row=json.loads(result_path.read_text(encoding='utf-8'))
        print(f'DONE {job["id"]}: p_L={row["certified_lower"]:.13g}, seconds={row["elapsed_seconds"]:.2f}, fits={row["attempts"]}',flush=True)
    write(study/'progress.json',dict(status='stage_completed',stage=stage,completed=len(completed(study))))


def summarize(study):
    """Export empirical results; neither PPT nor old values are optimizer targets."""
    import statistics
    rows=completed(study)
    if not rows: raise ValueError('No completed cases')
    import numpy as np
    for row in rows:
        experiment=json.loads((Path(row['directory'])/'experiment.json').read_text(encoding='utf-8'))
        history=experiment['workflow']['history'] if experiment['mode']=='search' else [experiment['first_attempt']]
        best=next(h for h in history if Path(h['directory'])==Path(row['best_record']).parent)
        row['best_fit_accuracy_reached']=best['training']['fitting_accuracy_reached']
        row['distinct_trial_points']=len({h['training']['p_test'] for h in history})
        with np.load(row['best_record'],allow_pickle=False) as archive:
            weights=archive['weights_rational'];weights=weights/weights.sum()
        row['effective_seed_weights']=float(1/np.sum(weights**2))
        row['raw_parameter_count']=row['k']*(4*row['n']+1)
    directory=study/('summary_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    directory.mkdir(exist_ok=False)
    columns=('id','stage','n','k','seed','variant','certified_lower','ppt','elapsed_seconds',
             'trials','attempts','fit_successes','adam_steps','lbfgs_steps',
             'best_p_test','best_residual_upper','correction_upper','best_fit_accuracy_reached',
             'distinct_trial_points','effective_seed_weights','raw_parameter_count','directory')
    with (directory/'all_runs.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=columns,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)
    selections=[]
    for n in sorted({r['n'] for r in rows}):
        candidates=[r for r in rows if r['n']==n and r['seed']==42 and r['config']['mode']=='search'
                    and r['config']['fit']['residual_goal']==1e-9]
        winner=max(candidates,key=lambda r:r['certified_lower'])
        # Report a speed/quality option as well; 0.01% is an explicit decision tolerance.
        near=[r for r in candidates if r['certified_lower']>=winner['certified_lower']*(1-1e-4)]
        efficient=min(near,key=lambda r:r['elapsed_seconds'])
        validation=[winner]+[r for r in rows if r['stage']=='stability' and r['n']==n]
        selections.append(dict(n=n, selected_seed42=winner['id'], efficient_seed42=efficient['id'],
            selected_config=winner['config'], efficient_config=efficient['config'],
            seed42_lower=winner['certified_lower'], seed42_seconds=winner['elapsed_seconds'],
            independent_seeds=[r['seed'] for r in validation],
            lower_min=min(r['certified_lower'] for r in validation),
            lower_median=statistics.median(r['certified_lower'] for r in validation),
            lower_max=max(r['certified_lower'] for r in validation),
            seconds_median=statistics.median(r['elapsed_seconds'] for r in validation)))
    write(directory/'recommendations.json',dict(rows=selections,
        meaning='Selected within the tested finite grid at seed 42, then evaluated on held-out seeds if present. No global-optimum or guaranteed threshold claim.',
        efficient_rule='Fastest seed-42 run at residual_goal=1e-9 within 0.01% of the largest lower bound among those candidates.'))
    diagnostic=[]
    for row in rows:
        if row['stage']!='diagnostics' or row['variant']=='fixed_baseline':continue
        baseline=next(r for r in rows if r['n']==row['n'] and r['k']==row['k'] and
                      (r['variant']=='fixed_baseline' if row['config']['mode']=='fixed' else r['stage']=='screening'))
        diagnostic.append(dict(n=row['n'],k=row['k'],change=row['variant'],baseline_lower=baseline['certified_lower'],
            changed_lower=row['certified_lower'],relative_change=(row['certified_lower']/baseline['certified_lower']-1),
            baseline_seconds=baseline['elapsed_seconds'],changed_seconds=row['elapsed_seconds'],
            mode=row['config']['mode'],p_test=row['config']['trial']['p_test'],
            baseline_residual=baseline['best_residual_upper'],changed_residual=row['best_residual_upper']))
    write(directory/'diagnostics.json',diagnostic)
    with (directory/'diagnostics.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        if diagnostic:
            writer=csv.DictWriter(handle,fieldnames=list(diagnostic[0]));writer.writeheader();writer.writerows(diagnostic)
    lines=['# W 态 N=3–10 参数对比（有限预算实测）','',
        f'已完成 {len(rows)} 次独立运行。主对照固定残差目标 1e-9。完整搜索从 PPT 首点和新随机因子开始，未输入旧下界或历史分解。固定点诊断使用本轮筛选下界的 95%，仅比较优化器，不纳入边界搜索推荐。',
        '每份最优保存分解均再次独立认证；数值是可分性下界，不是真实阈值或全局最优性声明。表内下界统一向下截取至小数点后 12 位；CSV、JSON 和证书保留原数值。','',
        '## 各粒子数的候选设置','',
        '先在 seed=42 的已测试设置中选取最大下界，再以 seed=43、44 检查该设置。只统计已完成的独立种子，不把单种子结果冒充稳定性保证。',
        '“省时设置”指 seed=42 中距该最大下界不超过 0.01% 的最快设置；0.01% 是选型容差，不是证明误差。','',
        '| N | seed42 最佳配置 | seed42 p_L | 已测种子 | p_L 最小值 | 中位数 | 最大值 | 省时配置 |',
        '|---|---|---:|---|---:|---:|---:|---|']
    for s in selections:
        lines.append(f"| {s['n']} | {s['selected_seed42']} | {display_lower(s['seed42_lower'])} | {s['independent_seeds']} | {display_lower(s['lower_min'])} | {display_lower(s['lower_median'])} | {display_lower(s['lower_max'])} | {s['efficient_seed42']} |")
    lines+=['','## K 筛选：同一预算、同一主 seed','',
        '中等预算：Adam 300+300+150，学习率 0.03/0.003/0.0003，L-BFGS 600；30 轮、最多 40 次拟合。',
        'K 改变会改变参数维数和实际随机因子，不等于把同一初始物理态仅增加冗余坐标。','',
        '| N | K=16 下界 / 秒 | K=32 下界 / 秒 | K=64 下界 / 秒 |', '|---|---|---|---|']
    for n in sorted({r['n'] for r in rows}):
        cells=[]
        for k in (16,32,64):
            found=[r for r in rows if r['n']==n and r['k']==k and r['stage']=='screening']
            cells.append(f"{display_lower(found[0]['certified_lower'])} / {found[0]['elapsed_seconds']:.2f}" if found else '未完成')
        lines.append('| '+str(n)+' | '+' | '.join(cells)+' |')
    lines+=['','## 单项参数敏感性','',
        '在 N=4、7、10，基于各自筛选出的 K，每次只改变所列设置。fixed_* 使用同一固定可见度、同一新随机初始态；restart1 和 resolution_fine 为完整搜索。高预算 high 配置同时改变 Adam、L-BFGS 和试探分辨率，不用于单因素归因。',
        '以下是固定 seed=42 的有限运行观察；更多步数可能改变学习率日程及后续选点，不能由单次结果推断普遍规律。','',
        '| N | 变化 | 原下界 | 新下界 | 相对变化 | 原耗时/秒 | 新耗时/秒 |','|---|---|---:|---:|---:|---:|---:|']
    for d in diagnostic:
        lines.append(f"| {d['n']} | {d['change']} | {display_lower(d['baseline_lower'])} | {display_lower(d['changed_lower'])} | {100*d['relative_change']:+.5f}% | {d['baseline_seconds']:.2f} | {d['changed_seconds']:.2f} |")
    lines+=['','## 解释与使用边界','',
        '- 更大的 K 增加可表达分解的容量，但随机初始化的非凸优化可能更难、耗时更长，有限预算结果不保证单调提高。',
        '- 更严格的拟合容差可能减少能继续上调的次数；较松容差又可能增大证书修正。证书始终由式(14)独立计算。',
        '- 最高认证下界可能来自 Accuracy reached=False 的分解；该标志只评估数值拟合容差。all_runs.csv 同时列出最优记录的拟合标志和认证残差。',
        '- 固定试探点且保留全部已有迭代时，最佳未缩放损失不会随追加迭代变差。但另一次全搜索使用不同日程和试探轨迹时，最终下界未必更高。',
        '- L-BFGS 正缩放不改变精确数学极小点，却会影响有限精度线搜索，因此需记录尺度。',
        '- 本次每例单独进程，耗时含首次 JIT、模型准备、拟合和主认证，排除模块导入和额外独立复核；系统负载仍可能影响计时。',
        '- 三个随机种子只能描述这三次的波动，不能保证所有种子、其他量子态或其他纠缠结构的表现。',
        '- 详尽配置、逐次拟合、源码哈希、最优 NPZ 均保存在 ../cases/；本表不是用论文已知下界强制生成的。','']
    (directory/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
        best_by_n={n:max(r['certified_lower'] for r in rows if r['stage']=='screening' and r['n']==n)
                   for n in {r['n'] for r in rows if r['stage']=='screening'}}
        for k in (16,32,64):
            points=sorted((r for r in rows if r['stage']=='screening' and r['k']==k),key=lambda r:r['n'])
            axes[0].plot([r['n'] for r in points],
                         [100*(best_by_n[r['n']]-r['certified_lower'])/best_by_n[r['n']] for r in points],
                         '-o',label=f'K={k}')
            axes[1].plot([r['n'] for r in points],[r['elapsed_seconds'] for r in points],'-o',label=f'K={k}')
        axes[0].set(xlabel='N',ylabel='Shortfall from best tested K at each N (%)')
        axes[1].set(xlabel='N',ylabel='Complete run time (s)',yscale='log')
        fig.suptitle('K comparison: identical medium budgets, master seed 42')
        for ax in axes:ax.grid(alpha=.25);ax.legend()
        fig.savefig(directory/'K_comparison.png',dpi=180);fig.savefig(directory/'K_comparison.pdf');plt.close(fig)
        # Compare complete search trajectories without attributing all changes
        # in a multi-parameter profile to a single optimizer hyperparameter.
        curves=[]
        old_path=ROOT/'results'/'experiment_20261129_160639_67a3ef5d'/'experiment.json'
        if old_path.exists():
            curves.append(('Previous search, K=48',json.loads(old_path.read_text(encoding='utf-8'))))
        for case_id,label in (
            ('N10_K048_original_short_v2_s42','Repaired search, same short budget'),
            ('N10_K032_medium_s42','K=32, medium'),
            ('N10_K064_high_s42','K=64, high'),
            ('N10_K032_capacity_high_s42','K=32, high'),
            ('N10_K064_resolution_fine_s42','K=64, medium, finer proposals')):
            matched=next((r for r in rows if r['id']==case_id),None)
            if matched:
                curves.append((label,json.loads((Path(matched['directory'])/'experiment.json').read_text(encoding='utf-8'))))
        if curves:
            fig,(ax,zoom)=plt.subplots(1,2,figsize=(13,4.8),constrained_layout=True)
            for index,(label,record) in enumerate(curves):
                best=0.0;trace=[0.0]
                for attempt in record['workflow']['history']:
                    cert=attempt['certificate']
                    if cert['status']=='certified':best=max(best,cert['certified_lower'])
                    trace.append(best/record['p_test'])
                color='black' if label.startswith('Previous') else f'C{index-1}'
                ax.plot(range(len(trace)),trace,marker='s' if index==0 else 'o',markersize=3,
                        color=color,linestyle='--' if index==0 else '-',zorder=10 if index==0 else 2,label=label)
                if label.startswith('Previous'):
                    ax.annotate('Previous run stopped',xy=(len(trace)-1,trace[-1]),
                                xytext=(9,.42),arrowprops=dict(arrowstyle='->'),fontsize=8)
                if label.startswith('K='):
                    zoom.plot(range(len(trace)),[value*record['p_test'] for value in trace],
                              '-o',markersize=2.5,color=color,label=label)
            ax.set(xlabel='Completed fit attempts',ylabel='Best certified lower / PPT start',
                   title='Full search trajectories')
            zoom.set(xlabel='Completed fit attempts',ylabel='Best certified lower',
                     xlim=(8,40),ylim=(.001448,.001453),title='Zoom: stronger configurations')
            zoom.ticklabel_format(axis='y',style='sci',scilimits=(0,0),useOffset=False)
            for axis in (ax,zoom):axis.grid(alpha=.25);axis.legend(fontsize=7,loc='lower right')
            fig.suptitle('W state, N=10: master seed 42')
            fig.savefig(directory/'W10_progress.png',dpi=180)
            fig.savefig(directory/'W10_progress.pdf');plt.close(fig)
        fig,(ax,relative)=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
        ns=[s['n'] for s in selections]
        mid=[s['lower_median'] for s in selections]
        ax.errorbar(ns,mid,yerr=[[s['lower_median']-s['lower_min'] for s in selections],
                                [s['lower_max']-s['lower_median'] for s in selections]],fmt='o-',capsize=4)
        ax.set(xlabel='N',ylabel='Certified lower (median and observed seed range)',yscale='log');ax.grid(alpha=.25)
        for seed,marker in ((42,'s'),(43,'o'),(44,'^')):
            values=[]
            for selected in selections:
                match=next((r for r in rows if r['id']==selected['selected_seed42']),None) if seed==42 else next(
                    (r for r in rows if r['stage']=='stability' and r['n']==selected['n'] and r['seed']==seed),None)
                if match:values.append((selected['n'],100*(match['certified_lower']/selected['seed42_lower']-1)))
            relative.plot([n for n,value in values],[value for n,value in values],marker=marker,label=f'Seed {seed}')
        relative.axhline(0,color='gray',linewidth=.7)
        relative.set(xlabel='N',ylabel='Change from seed-42 lower (%)')
        relative.grid(alpha=.25);relative.legend(fontsize=8)
        fig.suptitle('Selected configurations: three observed master seeds')
        fig.savefig(directory/'seed_stability.png',dpi=180);fig.savefig(directory/'seed_stability.pdf');plt.close(fig)
    except ImportError:
        pass
    print('SUMMARY',directory,flush=True)
    return directory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=STAGES)
    parser.add_argument('--study',type=Path)
    parser.add_argument('--sizes',type=int,nargs='+',default=list(range(3,11)))
    parser.add_argument('--worker',type=Path)
    parser.add_argument('--summarize',action='store_true')
    args=parser.parse_args()
    if args.worker:
        worker(args.worker);return
    if args.summarize:
        if args.study is None:parser.error('--summarize requires --study')
        summarize(args.study.resolve());return
    if args.phase is None:parser.error('--phase is required')
    if any(n not in range(3,11) for n in args.sizes):parser.error('Study accepts N=3..10')
    study=args.study or ROOT/'results'/('w_study_20261130_'+uuid.uuid4().hex[:8])
    study=study.resolve();study.mkdir(parents=True,exist_ok=True)
    print('STUDY',study,flush=True)
    run_stage(study,args.phase,args.sizes)


if __name__=='__main__':main()
