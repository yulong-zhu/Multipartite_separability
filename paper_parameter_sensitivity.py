"""Paper figures and a declared paired Adam-budget control; numerical core untouched.

Run with the project's original .venv. Each control has its own worker process,
PPT start, saved experiment and independent verification. --render reads results.
"""
import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parent
STUDY = ROOT/'results/w_study_20261130'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def hashes():
    return {str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [ROOT/'p0.py',*sorted((ROOT/'separability').rglob('*.py'))]}


def run_controls(output):
    from w_study import digest
    baseline=read(STUDY/'cases/N07_K016_resolution_fine_s42/result.json')
    current_hashes=hashes()
    assert all(baseline['source_sha256'][k]==v for k,v in current_hashes.items()), 'Numerical core differs from source study'
    plan_path=output/'plan.json'
    if plan_path.exists():
        plan=read(plan_path)
        assert plan['core_sha256']==current_hashes
    else:
        jobs=[]
        # Fixed in advance: 3 paired seeds and alternating order, no parameter hunt.
        for seed,order in ((42,('short','long')),(43,('long','short')),(44,('short','long'))):
            for variant in order:
                config=deepcopy(baseline['config'])
                config['seed']=seed
                config.pop('output',None)
                config['fit']['phases']=([[.03,300],[.003,300],[.0003,150]] if variant=='short'
                                         else [[.03,1000],[.003,1000],[.0003,500]])
                jobs.append(dict(id=f'N07_K016_adam_{variant}_s{seed}',stage='paper_budget_control',
                                 variant=variant,config=config))
        plan=dict(created=datetime.now().isoformat(),jobs=jobs,core_sha256=current_hashes,
            question='Paired full-search sensitivity to Adam phase lengths at fixed N=7,K=16,LB600,min_step=1e-5*PPT,goal1e-9 and outer budgets.',
            qualification='Changing phase length also rescales its cosine schedule. This is not appending iterations to an unchanged trajectory. Six fresh runs; display all seeds/outcomes.',
            historical_source='N07_K016_resolution_fine_s42',timing='Serial fresh worker processes; includes first JIT; no equal wall-time budget.')
        write(plan_path,plan)
    for index,job0 in enumerate(plan['jobs'],1):
        job=deepcopy(job0)
        folder=output/'cases'/job['id'];folder.mkdir(parents=True,exist_ok=True)
        job['config']['output']=str(folder)
        job['config_sha256']=digest(job['config'])
        result=folder/'result.json'
        if result.exists():
            assert read(result)['config_sha256']==job['config_sha256']
            continue
        write(folder/'job.json',job)
        write(output/'progress.json',dict(status='running',index=index,total=len(plan['jobs']),case=job['id']))
        print('START',index,len(plan['jobs']),job['id'],flush=True)
        with (folder/'console.log').open('w',encoding='utf-8') as log:
            worker=subprocess.run([sys.executable,'-X','utf8','-B',str(ROOT/'w_study.py'),'--worker',str(folder/'job.json')],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
        if worker.returncode:
            write(output/'progress.json',dict(status='failed',case=job['id'],returncode=worker.returncode))
            raise RuntimeError('Worker failed; inspect '+str(folder/'console.log'))
        row=read(result)
        print('DONE',job['id'],row['certified_lower'],row['elapsed_seconds'],flush=True)
    write(output/'progress.json',dict(status='controls_completed',cases=6))


def render(output):
    # Figure generation is implemented below; separate from the numerical controls.
    from analysis_tools.paper_parameter_figures import render_figures
    return render_figures(ROOT,STUDY,output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-controls',action='store_true')
    parser.add_argument('--render',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.run_controls and not args.render:parser.error('Choose --run-controls or --render')
    output=(args.output or ROOT/'results'/('paper_parameter_sensitivity_20261201_'+uuid.uuid4().hex[:8])).resolve()
    output.mkdir(parents=True,exist_ok=True)
    print('OUTPUT',output,flush=True)
    if args.run_controls:run_controls(output)
    if args.render:render(output)


if __name__=='__main__':main()
