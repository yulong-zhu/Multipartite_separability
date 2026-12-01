"""Audit archived evidence, reverify certificates, or launch a new calculation.

Run from the project root: python -m reproducibility --help.
Historical verification never calls the optimizer. Current-code reruns never
overwrite historical results, and must be requested by explicit record IDs.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import uuid

DEFAULT_MANIFEST = Path(__file__).with_name('manifest.json')


def load_manifest(path=DEFAULT_MANIFEST):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('format') != 'paper_reproduction_manifest_v1':
        raise ValueError('Unsupported reproduction manifest')
    ids = [r['id'] for r in manifest['records']]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate record IDs')
    for row in manifest['paper_rows']:
        if not set(row['records']) <= set(ids):
            raise ValueError('Unknown record in paper row ' + row['id'])
        if row['selected_record'] is not None and row['selected_record'] not in row['records']:
            raise ValueError('Selected record does not belong to row')
    return path, manifest


def select_records(manifest, ids=None, table=None):
    requested = set(ids or [])
    if table:
        matches = [r for r in manifest['paper_rows'] if r['table'] == table]
        if not matches:
            raise ValueError('Unknown table: ' + table)
        requested.update(rid for row in matches for rid in row['records'])
    if not requested:
        raise ValueError('Choose --record ID or --table; no large scan is implicit')
    lookup = {r['id']: r for r in manifest['records']}
    if requested - lookup.keys():
        raise ValueError('Unknown records: ' + ', '.join(sorted(requested - lookup.keys())))
    return [r for r in manifest['records'] if r['id'] in requested]


def asset_path(root, asset):
    path = (root / asset['path']).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Historical asset escapes its directory')
    return path


def check_asset(root, asset):
    path = asset_path(root, asset)
    if not path.is_file():
        return dict(path=asset['path'], status='missing')
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(path=asset['path'], status='ok' if actual == asset['sha256'] else 'hash_mismatch',
                expected_sha256=asset['sha256'], actual_sha256=actual)


def all_assets(value):
    if isinstance(value, dict):
        if 'path' in value and 'sha256' in value:
            yield value
        else:
            for item in value.values():
                yield from all_assets(item)
    elif isinstance(value, list):
        for item in value:
            yield from all_assets(item)


def audit_manifest(path=DEFAULT_MANIFEST):
    path, manifest = load_manifest(path)
    assets = {a['path']: a for a in all_assets(manifest)}
    checked = [check_asset(path.parent, a) for a in assets.values()]
    second = [r for r in manifest['paper_rows'] if r['table'] == 'II']
    counts = {str(n): sum(len(r['records']) for r in second if r['n'] == n) for n in range(7, 11)}
    if counts != {'7': 12, '8': 24, '9': 8, '10': 6}:
        raise ValueError('Table II scan does not match the declared 50 configurations')
    return dict(status='ok' if all(x['status'] == 'ok' for x in checked) else 'incomplete',
                table_II_counts=counts, records=len(manifest['records']), paper_rows=len(manifest['paper_rows']),
                ambiguous_rows=[r['id'] for r in manifest['paper_rows'] if r['selected_record'] is None],
                assets=checked,
                meaning='Hash and inventory audit only; this does not recompute membership certificates.')


def new_directory(output, prefix):
    path = Path(output).resolve() / (prefix + '_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, value):
    # Every caller uses a unique directory. Refuse replacement even there.
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def verify_record(manifest_path, record, timeout=3600):
    """Recompute using hash-pinned NumPy-only historical code in a subprocess."""
    completed = subprocess.run(
        [sys.executable, '-B', str(Path(__file__).with_name('frozen_worker.py')),
         str(Path(manifest_path).resolve()), record['id']],
        capture_output=True, text=True, encoding='utf-8', timeout=timeout,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0)
    if completed.returncode:
        return dict(record_id=record['id'], status='verification_failed', reason=completed.stderr.strip())
    fresh = json.loads(completed.stdout)
    original = record['certificate']
    same_domain = fresh.get('target') == original.get('target') and fresh.get('structure') == original.get('structure')
    valid = fresh.get('status') == 'certified' and same_domain
    q = fresh.get('certified_strength')
    # This comparison is directed: a larger q certifies a smaller visibility.
    confirms_original = valid and math.isfinite(q) and q <= original['certified_strength']
    return dict(record_id=record['id'], status='reverified' if confirms_original else 'changed_or_invalid',
                original_lower=record['historical_lower'],
                original_certified_noise=original['certified_strength'],
                confirms_original_endpoint=confirms_original, result=fresh,
                checkpoint_sha256=record['checkpoint']['sha256'],
                meaning='Frozen noise_v1 verifier; exact historical input, independent of training. A floating 1-q display is not a new directed-rounding endpoint.')


def rerun_config(record, output='results', p_test=None):
    config = copy.deepcopy(record['current_rerun'])
    config['output'] = str(output)
    if p_test is not None:
        config['trial']['p_test'] = p_test
    return config


def summary_rows(manifest):
    """One row per paper entry; do not silently pick among ambiguous sources."""
    lookup = {r['id']: r for r in manifest['records']}
    from p0 import ppt_upper_bound
    output = []
    for row in manifest['paper_rows']:
        record = lookup.get(row['selected_record'])
        item = dict(table=row['table'], paper_row=row['id'], n=row['n'], state=row['state'],
                    structure=row['structure'], value=row.get('value'),
                    paper_display=row.get('paper_display', row.get('paper_lower')),
                    selected_record=row['selected_record'], candidate_count=len(row['records']),
                    selection=row['selection'], historical_lower=None, ppt_reference=None,
                    lower_over_ppt=None, k=None, best_run_seconds=None,
                    verification_seconds=None, full_scan_seconds=None,
                    evidence='historical record; not a fresh verification')
        if record:
            item.update(historical_lower=record['historical_lower'], k=record['k_requested'],
                        best_run_seconds=record.get('total_seconds'),
                        verification_seconds=record.get('verification_seconds'))
            if row['table'] == 'II':
                ppt = ppt_upper_bound(row['n'], row['state'])
                item.update(ppt_reference=ppt, lower_over_ppt=record['historical_lower']/ppt,
                            full_scan_seconds=manifest['sources'][row['report_id']]['full_scan_seconds'])
        output.append(item)
    return output


def write_csv(path, rows):
    if not rows:
        raise ValueError('No rows to summarize')
    with Path(path).open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_reruns(paths):
    rows = []
    for path in paths:
        value = json.loads(Path(path).read_text(encoding='utf-8'))
        if value.get('dataset') != 'current_code_rerun':
            raise ValueError('Expected a current_code_rerun index: ' + str(path))
        for run in value['runs']:
            r = run['result']
            rows.append(dict(dataset='current_code_rerun', record_id=run['record_id'],
                             certified_lower=r['certified_lower'], elapsed_seconds=r['elapsed_seconds'],
                             directory=r['directory'], p_test=run['config']['trial']['p_test']))
    return rows


def plot_figure1(rows, directory):
    """Rebuild the scientific plot from the same 16 selected Table II rows."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    for state, marker in zip(('GHZ', 'W', 'Dicke', 'Cluster'), ('o', 's', '^', 'D')):
        points = sorted((r['n'], r['lower_over_ppt']) for r in rows if r['state'] == state)
        ax.plot(*zip(*points), marker=marker, label=state)
    ax.set(xlabel='Number of qubits N', ylabel=r'$p_L / p_{\mathrm{PPT}}$',
           xticks=[7, 8, 9, 10], ylim=(0, 1.035))
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(directory/'figure1_historical.pdf')
    fig.savefig(directory/'figure1_historical.png', dpi=220)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('audit', 'verify', 'rerun', 'summarize'):
        command = sub.add_parser(name)
        command.add_argument('--output', default='results')
        if name in ('verify', 'rerun'):
            command.add_argument('--record', action='append', default=[])
            command.add_argument('--table', choices=['I', 'II', 'III', 'IV', 'V', 'Cluster structures'])
        if name == 'verify':
            command.add_argument('--timeout', type=float, default=3600)
        if name == 'rerun':
            command.add_argument('--execute', action='store_true', help='Without this flag, only export explicit configs.')
            command.add_argument('--p-test', help='Optional explicit override, e.g. ppt or 0.15; recorded in config.')
        if name == 'summarize':
            command.add_argument('--rerun-index', type=Path, action='append', help='Summarize current reruns separately from history.')
            command.add_argument('--plot', action='store_true', help='Render historical Figure 1 using optional Matplotlib.')
    args = parser.parse_args(argv)
    manifest_path, manifest = load_manifest(args.manifest)
    directory = new_directory(args.output, 'paper_' + args.command)
    if args.command == 'audit':
        result = audit_manifest(manifest_path)
        write_json(directory/'audit.json', result)
        print('Audit:', result['status'], '| records:', result['records'], '| ambiguous rows:', result['ambiguous_rows'])
        if result['status'] != 'ok':
            raise SystemExit('Historical assets missing or changed. See ' + str(directory))
    elif args.command == 'verify':
        records = select_records(manifest, args.record, args.table)
        results = []
        for index, record in enumerate(records, 1):
            print(f'[{index}/{len(records)}] Verifying {record["id"]}', flush=True)
            try:
                result = verify_record(manifest_path, record, args.timeout)
            except (ValueError, subprocess.TimeoutExpired) as error:
                result = dict(record_id=record['id'], status='verification_failed', reason=str(error))
            results.append(result)
            write_json(directory/(record['id']+'.json'), result)
            print(result['status'], flush=True)
        write_json(directory/'verification.json', dict(dataset='historical_reverification', results=results))
        if any(r['status'] != 'reverified' for r in results):
            raise SystemExit('Some records did not confirm their original endpoint. See ' + str(directory))
    elif args.command == 'rerun':
        records = select_records(manifest, args.record, args.table)
        runs = []
        for record in records:
            config = rerun_config(record, directory, args.p_test)
            write_json(directory/(record['id']+'_config.json'), config)
            entry = dict(record_id=record['id'], config=config, note=record['rerun_note'])
            if args.execute:
                from run import run_experiment
                print('Starting a NEW calculation:', record['id'], flush=True)
                entry['result'] = run_experiment(config)
                write_json(directory/(record['id']+'_result.json'), entry)
            runs.append(entry)
        write_json(directory/'rerun.json', dict(dataset='current_code_rerun' if args.execute else 'current_code_rerun_plan',
                   manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(), runs=runs,
                   note='New calculation; do not replace manuscript historical numbers or historical timing with these results.'))
    else:
        if args.rerun_index:
            if args.plot:
                raise ValueError('--plot is for historical Table II only; do not mix datasets')
            write_csv(directory/'current_reruns.csv', summarize_reruns(args.rerun_index))
        else:
            rows = summary_rows(manifest)
            write_csv(directory/'paper_rows_historical.csv', rows)
            second = [row for row in rows if row['table'] == 'II']
            write_csv(directory/'figure1_tableII_tableVI_historical.csv', second)
            write_json(directory/'summary.json', dict(dataset='historical', rows=rows,
                       note='Figure 1 = historical lower / state-specific PPT. Table VI uses original scan/verification clocks, never current rerun clocks. Ambiguous manuscript rows retain null selected values.'))
            if args.plot:
                plot_figure1(second, directory)
    print('Saved:', directory)


if __name__ == '__main__':
    main()
