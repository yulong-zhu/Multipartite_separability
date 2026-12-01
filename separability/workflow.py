"""Section III steps (1)-(6): fit, save, independently verify, retain, search.

Trial proposals are numerical scheduling choices, not entanglement witnesses.
Only an independent certificate can update the reported lower bound.
"""
from pathlib import Path
from datetime import datetime
import uuid
import math
import time
import numpy as np
from .optimization import fit, make_fitter
from .records import save_record, save_json
from .certification import certify


def run_directory(output='results', prefix='run'):
    path = Path(output) / (prefix + '_' + datetime.now().strftime('%Y%m%d_%H%M%S')
                           + '_' + uuid.uuid4().hex[:8])
    path.mkdir(parents=True, exist_ok=False)
    return path


def _model_settings(model):
    """Record the effective ansatz, including seed rounding across partitions."""
    if model is None:  # Lightweight policy tests do not construct a JAX model.
        return None
    return dict(n=model.n, state=model.name, excitations=model.excitations,
                spec=model.spec, symmetry=model.symmetry, actual_seeds=model.k,
                terms_per_partition=model.terms_per_partition)


def fit_and_certify(model, p, output='results', **fit_settings):
    """One fit and one verification; a missed fit tolerance can still certify p_L."""
    started = time.perf_counter()
    params, training = fit(model, p, **fit_settings)
    params, result = _save_fitted(model, p, params, training, output)
    result['elapsed_seconds'] = time.perf_counter() - started
    result['model'] = _model_settings(model)
    result['mode'] = 'fixed'
    result['timing_scope'] = ('Fitting, checkpoint saving and verification; '
                              'excludes model construction and final run.json write')
    save_json(Path(result['directory']) / 'run.json', result)
    return params, result


def _save_fitted(model, p, params, training, output):
    """Persist exactly the decomposition that is independently verified."""
    started = time.perf_counter()
    directory = run_directory(output, 'fixed')
    record = save_record(directory / 'ensemble.npz', model, params, p)
    save_json(directory / 'training.json', training)
    saved = time.perf_counter()
    try:
        certificate = certify(record)
    except (ValueError, ArithmeticError) as error:
        certificate = dict(status='verification_failed', reason=str(error),
                           certified_lower=None)
    verified = time.perf_counter()
    save_json(directory / 'certificate.json', certificate)
    finished = time.perf_counter()
    timing = dict(fit_seconds=training.get('elapsed_seconds', 0.0),
                  record_save_seconds=saved - started,
                  verification_seconds=verified - saved,
                  certificate_save_seconds=finished - verified)
    return params, dict(directory=str(directory), training=training,
                        certificate=certificate, timing=timing,
                        elapsed_seconds=sum(timing.values()))


def _certified_lower(certificate, p):
    """Accept only successful finite certificates for this trial visibility."""
    lower = certificate.get('certified_lower')
    if (certificate.get('status') != 'certified' or lower is None
            or not math.isfinite(lower) or not 0 <= lower <= p):
        return None
    return float(lower)


def search(model, p_start=0.1, step=0.01, max_trials=8, min_step=1e-6,
           output='results', seed=42, *, restarts=2, max_attempts=None, verbose=False,
           **fit_settings):
    """Implement Section III step (6) with explicit finite-budget proposals.

    Promote p only after BOTH the fit tolerance and independent verification
    succeed. A failed fit may still improve the certified lower bound. After an
    unresolved trial, retreat halfway toward that lower bound; this can move far
    below p_start-step. A successful trial approaches a higher unresolved trial
    by half the remaining distance, or increases by step when none exists.

    Unresolved trials are scheduling hints, never certified upper bounds.
    min_step controls proposals only, not convergence or certificate acceptance.
    A small failed retreat repeats/refines the same point while budget remains.
    A small successful advance visits the unresolved point itself. Keep older,
    higher unresolved trials so that an early failed fit cannot permanently cap
    later exploration. Only the finite budgets (or success at p=1) stop a search.
    """
    if (not all(math.isfinite(x) for x in (p_start, step, min_step))
            or not 0 <= p_start <= 1 or not 0 < step <= 1 or not 0 < min_step <= 1
            or isinstance(max_trials, bool) or not isinstance(max_trials, int) or max_trials < 1
            or isinstance(restarts, bool) or not isinstance(restarts, int) or restarts < 1):
        raise ValueError('Invalid finite search settings')
    if max_attempts is None:
        max_attempts = max_trials * restarts
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError('Positive integer max_attempts required')
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('Nonnegative integer seed required')

    started = time.perf_counter()
    fitter = make_fitter(model, **fit_settings)
    directory = run_directory(output, 'search')
    setup_seconds = time.perf_counter() - started
    restart_rng = np.random.default_rng(np.random.SeedSequence(int(seed)))
    p = float(p_start)
    unresolved_points = set()
    best_lower = 0.0
    best_record = None
    best_params = None
    history = []
    proposals = []
    stop_reason = 'trial budget'

    for trial in range(max_trials):
        trial_succeeded = False
        trial_lower = None
        for restart in range(min(restarts, max_attempts - len(history))):
            initial = best_params if restart == 0 else None
            fit_seed = int(seed) if not history else int(restart_rng.integers(0, 2**32 - 1))
            params, training = fitter(p, seed=fit_seed, params=initial)
            params, result = _save_fitted(model, p, params, training, directory)
            lower = _certified_lower(result['certificate'], p)
            promotion_eligible = (bool(training['fitting_accuracy_reached'])
                                  and lower is not None)
            history.append(dict(trial=trial, restart=restart, p_test=p, fit_seed=fit_seed,
                                initialization='warm start' if initial is not None else 'random',
                                promotion_eligible=promotion_eligible, **result))
            if lower is not None:
                trial_lower = lower if trial_lower is None else max(trial_lower, lower)
                if best_record is None or lower > best_lower:
                    best_lower = lower
                    best_record = str(Path(result['directory']) / 'ensemble.npz')
                    best_params = params
            if promotion_eligible:
                trial_succeeded = True
                break

        if verbose:
            print(f"[{trial + 1}/{max_trials}] p_test={p:.10g}  "
                  f"fit+verification={trial_succeeded}  trial p_L={trial_lower}  "
                  f"best p_L={best_lower:.10g}", flush=True)
        # Preserve completed work if a long search is interrupted.
        save_json(directory / 'progress.json', dict(
            status='running', certified_lower=best_lower, best_record=best_record,
            history=history, proposals=proposals,
            elapsed_seconds=time.perf_counter() - started))
        if len(history) >= max_attempts:
            stop_reason = 'fit attempt budget'
            break
        if trial + 1 >= max_trials:
            break

        if trial_succeeded:
            # Discard resolved scheduling hints, retaining higher failed trials.
            unresolved_points = {value for value in unresolved_points if value > p}
            unresolved = min(unresolved_points) if unresolved_points else None
            if p == 1.0:
                stop_reason = 'fit and verification succeeded at p=1'
                break
            if unresolved is None:
                next_p = min(1.0, p + step)
                action = 'increase after fit and verification'
            else:
                next_p = p + (unresolved - p) / 2
                action = 'increase halfway toward unresolved trial'
                if next_p - p < min_step or next_p == p:
                    next_p = unresolved
                    action = 'revisit unresolved trial after successful refinement'
            if next_p == p:  # Addition may round to p for an extremely tiny step.
                next_p = float(np.nextafter(p, 1.0))
                action = 'increase to next representable visibility after success'
        else:
            if p > best_lower:
                unresolved_points.add(p)
            unresolved = min(unresolved_points) if unresolved_points else None
            next_p = best_lower + (p - best_lower) / 2
            action = 'retreat halfway toward certified lower bound'
            if abs(next_p - p) < min_step or next_p == p:
                next_p = p
                action = 'refine same unresolved trial within remaining budget'

        proposal = dict(trial=trial, p_test=p, next_p=next_p, action=action,
                        unresolved_trial=unresolved,
                        unresolved_trials=sorted(unresolved_points),
                        best_certified_lower=best_lower)
        proposals.append(proposal)
        p = next_p

    timing_names = ('fit_seconds', 'record_save_seconds', 'verification_seconds',
                    'certificate_save_seconds')
    timing = {key: sum(row.get('timing', {}).get(key, 0.0) for row in history)
              for key in timing_names}
    timing['setup_seconds'] = setup_seconds
    summary = dict(directory=str(directory), mode='search', certified_lower=best_lower,
        best_record=best_record, history=history, proposals=proposals,
        initial_certificate='I/D is fully separable at p=0',
        trials_completed=history[-1]['trial'] + 1, attempts=len(history),
        stop_reason=stop_reason, elapsed_seconds=time.perf_counter() - started,
        timing=timing, model=_model_settings(model),
        settings=dict(p_start=float(p_start), initial_step=step, initial_seed=int(seed),
                      max_trials=max_trials, min_step=min_step, restarts=restarts,
                      max_attempts=max_attempts, proposal_policy='fit_accuracy_refine_and_revisit_v2'),
        fit_settings=history[0]['training'].get('settings', {}),
        timing_scope='All fitting, checkpoint saving and verification; excludes model construction and final search.json write',
        meaning='Largest certified lower bound in this finite search; unresolved trials are not upper bounds; no global optimality claim')
    save_json(directory / 'search.json', summary)
    save_json(directory / 'progress.json', dict(status='completed', **summary))
    return summary
