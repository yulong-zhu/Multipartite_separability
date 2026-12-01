"""Shared notebook/CLI entry: one fixed trial OR one Section III search.

Use --config for a fully specified experiment. All effective settings are saved;
the initial point in search mode is the first attempt, never a separate fit.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

from p0 import resolve_trial_visibility
from separability.structures import make_spec
from separability.ensemble import Ensemble
from separability.workflow import fit_and_certify, search, run_directory, _certified_lower
from separability.records import save_json


DEFAULT_CONFIG = dict(
    mode='search', seed=42, output='results',
    model=dict(n=5, state='W', structure='FSEP', value=None, cut=None,
               partitions=None, max_partitions=2048, k=48, symmetry='auto', excitations=None),
    trial=dict(p_test='ppt'),
    fit=dict(phases=[[0.03, 120], [0.003, 120]], lbfgs_steps=200,
             residual_goal=1e-9, adam_epsilon=1e-14, cosine_decay=True,
             chunk_size=50, lbfgs_scale=1e6),
    search=dict(step=0.01, max_trials=30, min_step=1e-6, restarts=2, max_attempts=40),
)


def normalize_config(config):
    """Fill documented defaults and reject misspelled/unused settings."""
    if not isinstance(config, dict):
        raise ValueError('Experiment config must be an object')
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f'Unknown experiment settings: {sorted(unknown)}')
    effective = deepcopy(DEFAULT_CONFIG)
    for key, value in config.items():
        if isinstance(effective[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f'{key} settings must be an object')
            unknown = set(value) - set(effective[key])
            if unknown:
                raise ValueError(f'Unknown {key} settings: {sorted(unknown)}')
            effective[key].update(deepcopy(value))
        else:
            effective[key] = value
    if effective['mode'] not in ('fixed', 'search'):
        raise ValueError('mode must be fixed or search')
    seed = effective['seed']
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32)')
    if not isinstance(effective['fit']['cosine_decay'], bool):
        raise ValueError('cosine_decay must be true or false')
    if not isinstance(effective['output'], (str, Path)):
        raise ValueError('output must be a directory path')
    effective['output'] = str(effective['output'])
    # Tuples become lists as in JSON, so notebook/CLI comparisons agree.
    return json.loads(json.dumps(effective, allow_nan=False))


def prepare_experiment(config):
    """Build the exact declared model once; no fit or dense diagnostics here."""
    started = time.perf_counter()
    config = normalize_config(config)
    args = config['model']
    spec = make_spec(args['n'], args['structure'], args['value'], cut=args['cut'],
                     partitions=args['partitions'], max_partitions=args['max_partitions'])
    model = Ensemble(args['n'], args['state'], spec, k=args['k'],
                     symmetry=args['symmetry'], excitations=args['excitations'])
    p_test = resolve_trial_visibility(config['trial']['p_test'], model.n,
                                      model.name, model.excitations)
    return dict(config=config, model=model, p_test=p_test,
                elapsed_seconds=time.perf_counter()-started)


def _source_hashes():
    root = Path(__file__).resolve().parent
    paths = [root/'run.py', root/'p0.py', *sorted((root/'separability').rglob('*.py'))]
    return {str(path.relative_to(root)).replace('\\', '/'):
            hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def run_experiment(config, *, prepared=None, verbose=True):
    """Execute once and retain full configuration, first attempt and total timing.

    Notebook model preparation may occur in a previous cell. Its actual duration
    is added to this call; time spent waiting between cells is never counted.
    """
    config = normalize_config(config)
    prepared = prepare_experiment(config) if prepared is None else prepared
    if prepared['config'] != config:
        raise ValueError('Configuration changed after model preparation; rerun preparation')
    started = time.perf_counter()
    model, p_test = prepared['model'], prepared['p_test']
    directory = run_directory(config['output'], 'experiment')
    save_json(directory/'config.json', config)
    info = dict(mode=config['mode'], directory=str(directory), config=config,
                p_test=p_test, source_sha256=_source_hashes(),
                actual_model=dict(n=model.n, state=model.name, excitations=model.excitations,
                                  spec=model.spec, k=model.k,
                                  terms_per_partition=model.terms_per_partition,
                                  symmetry=model.symmetry), status='running')
    save_json(directory/'experiment.json', info)
    try:
        if config['mode'] == 'search':
            result = search(model, p_start=p_test, output=directory, seed=config['seed'],
                            verbose=verbose, **config['search'], **config['fit'])
            first = result['history'][0]
            lower, checkpoint = result['certified_lower'], result['best_record']
        else:
            _, result = fit_and_certify(model, p_test, output=directory,
                                        seed=config['seed'], **config['fit'])
            first = result
            value = _certified_lower(result['certificate'], p_test)
            lower = value if value is not None else 0.0
            checkpoint = str(Path(result['directory'])/'ensemble.npz') if value is not None else None
        elapsed = prepared['elapsed_seconds'] + time.perf_counter()-started
        info.update(status='completed', certified_lower=lower, best_record=checkpoint,
                    first_attempt=first, workflow=result, elapsed_seconds=elapsed,
                    timing=dict(preparation_seconds=prepared['elapsed_seconds'],
                                workflow_seconds=result['elapsed_seconds'],
                                measurement='Model preparation + fit/save/verify + orchestration; '
                                            'includes first JIT, excludes inter-cell waiting and imports'),
                    meaning='Largest independently certified lower bound obtained in this run; '
                            'p=0 follows from I/D if no positive certificate; no global optimality claim')
        save_json(directory/'experiment.json', info)
    except BaseException as error:
        info.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                    reason=f'{type(error).__name__}: {error}',
                    elapsed_seconds=prepared['elapsed_seconds']+time.perf_counter()-started)
        save_json(directory/'experiment.json', info)
        raise
    return info


def print_result(result):
    first = result['first_attempt']
    print('Saved experiment:', result['directory'])
    print('Mode:', result['mode'], 'Initial P_TEST:', result['p_test'])
    print('First fit residual:', first['training']['residual_frobenius'])
    print('First fitting accuracy reached:', first['training']['fitting_accuracy_reached'])
    print('First certificate status:', first['certificate']['status'])
    print('First certified p_L:', first['certificate'].get('certified_lower'))
    print('Best certified p_L:', result['certified_lower'])
    print('Best decomposition:', result['best_record'])
    if result['mode'] == 'search':
        print('Stop reason:', result['workflow']['stop_reason'])
        print('Trial points:', result['workflow']['trials_completed'],
              'Fit attempts:', result['workflow']['attempts'])
    print(f"Complete computation time (s): {result['elapsed_seconds']:.3f}")


def _json_argument(value):
    try:
        return json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError('Use JSON, e.g. 3, [2,2], or [[0,2],[1]]') from error


def parse_config(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument('--config', type=Path, help='JSON experiment config; explicit flags override it')
    preset.add_argument('--w-profile', choices=['quality','economy'],
                        help='Measured W/FSEP profile for --n; explicit flags override settings')
    parser.add_argument('--mode', choices=['fixed', 'search'])
    parser.add_argument('--state', choices=['GHZ', 'W', 'Dicke', 'Cluster'])
    parser.add_argument('--n', type=int)
    parser.add_argument('--structure')
    parser.add_argument('--value', type=_json_argument, help='Integer, or PATTERN block-size list')
    parser.add_argument('--cut', type=_json_argument, help='FIXED partition, e.g. [[0,2],[1]]')
    parser.add_argument('--partitions', type=_json_argument, help='CUSTOM nested partition list')
    parser.add_argument('--max-partitions', type=int)
    parser.add_argument('--excitations', type=int)
    parser.add_argument('--k', type=int)
    parser.add_argument('--symmetry', choices=['auto', 'none', 'stabilizer', 'orbit'])
    trial = parser.add_mutually_exclusive_group()
    trial.add_argument('--p', type=float)
    trial.add_argument('--ppt', action='store_true')
    adam = parser.add_mutually_exclusive_group()
    adam.add_argument('--adam-phases', type=_json_argument, help='[[rate,steps],...]')
    adam.add_argument('--adam-steps', type=int, help='Two stages at 0.03 and 0.003 (compatibility)')
    parser.add_argument('--lbfgs-steps', type=int)
    parser.add_argument('--lbfgs-scale', type=float)
    parser.add_argument('--residual-goal', type=float)
    parser.add_argument('--adam-epsilon', type=float)
    parser.add_argument('--cosine-decay', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--chunk-size', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--search-trials', type=int, help='0 selects fixed mode; positive selects search')
    parser.add_argument('--step', type=float)
    parser.add_argument('--min-step', type=float)
    parser.add_argument('--restarts', type=int)
    parser.add_argument('--max-attempts', type=int)
    parser.add_argument('--output')
    parser.add_argument('--dry-run', action='store_true', help='Print resolved config without fitting')
    args = parser.parse_args(argv)
    if args.w_profile:
        from w_parameters import recommended_w_config
        if args.state not in (None,'W') or args.structure not in (None,'FSEP'):
            parser.error('--w-profile applies only to W/FSEP')
        base= recommended_w_config(args.n if args.n is not None else 5,args.w_profile)
    else:
        base=json.loads(args.config.read_text(encoding='utf-8-sig')) if args.config else {}
    config = normalize_config(base)
    for key in ('mode', 'seed', 'output'):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    for key in config['model']:
        if getattr(args, key) is not None:
            config['model'][key] = getattr(args, key)
    for key in ('lbfgs_steps', 'lbfgs_scale', 'residual_goal', 'adam_epsilon', 'cosine_decay', 'chunk_size'):
        if getattr(args, key) is not None:
            config['fit'][key] = getattr(args, key)
    if args.adam_phases is not None:
        config['fit']['phases'] = args.adam_phases
    elif args.adam_steps is not None:
        config['fit']['phases'] = [[0.03, args.adam_steps], [0.003, args.adam_steps]]
    if args.ppt:
        config['trial']['p_test'] = 'ppt'
    elif args.p is not None:
        config['trial']['p_test'] = args.p
    for key in ('step', 'min_step', 'restarts', 'max_attempts'):
        if getattr(args, key) is not None:
            config['search'][key] = getattr(args, key)
    if args.search_trials is not None:
        if args.search_trials < 0:
            parser.error('--search-trials must be nonnegative')
        implied = 'search' if args.search_trials else 'fixed'
        if args.mode is not None and args.mode != implied:
            parser.error('--mode conflicts with --search-trials')
        config['mode'] = implied
        if args.search_trials:
            config['search']['max_trials'] = args.search_trials
    return normalize_config(config), args.dry_run


def main(argv=None):
    config, dry_run = parse_config(argv)
    if dry_run:
        prepared = prepare_experiment(config)
        print(json.dumps(dict(config=config, resolved_p_test=prepared['p_test'],
                              spec=prepared['model'].spec), ensure_ascii=False, indent=2))
    else:
        print_result(run_experiment(config))


if __name__ == '__main__':
    main()
