"""Section III step (3): staged Adam, then optional Optax L-BFGS.

Hyperparameters are explicit implementation choices, not unspecified paper facts.
Each phase resets Adam moments/counter and starts from the best finite iterate.
"""
import math
import time
from functools import partial
import numpy as np
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import optax

DEFAULT_PHASES=((0.03,3000),(0.003,4000),(0.0003,6000),(0.00003,6000))


def make_fitter(model, *, phases=DEFAULT_PHASES, lbfgs_steps=0, residual_goal=1e-10,
                adam_epsilon=1e-14, cosine_decay=True, chunk_size=100, lbfgs_scale=1.0):
    """Build a fitter whose JAX kernels accept the visibility as a runtime scalar."""
    phases = tuple(phases)
    if not np.isfinite(residual_goal) or residual_goal <= 0:
        raise ValueError('Positive finite residual_goal required')
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError('Positive integer chunk_size required')
    if not isinstance(lbfgs_steps, int) or lbfgs_steps < 0:
        raise ValueError('lbfgs_steps must be a nonnegative integer')
    if not np.isfinite(lbfgs_scale) or lbfgs_scale <= 0:
        raise ValueError('Positive finite lbfgs_scale required')
    if any(not np.isfinite(lr) or lr <= 0 or not isinstance(steps, int) or steps < 1
           for lr, steps in phases):
        raise ValueError('Each Adam phase needs positive rate and integer step count')

    loss = jax.jit(model.loss)
    gradient = jax.grad(loss)
    loss_goal = model.d * residual_goal**2

    def retain(best, best_value, candidate, visibility):
        value = loss(candidate, visibility)
        better = model.valid(candidate) & jnp.isfinite(value) & (value < best_value)
        return (jax.tree.map(lambda a, b: jnp.where(better, b, a), best, candidate),
                jnp.where(better, value, best_value))

    def adam_block(optimizer):
        @partial(jax.jit, static_argnames=('count',))
        def run(carry, visibility, count):
            def update_step(carry, _):
                current, state, best, best_value = carry
                grad = gradient(current, visibility)
                update, state = optimizer.update(grad, state, current)
                current = optax.apply_updates(current, update)
                best, best_value = retain(best, best_value, current, visibility)
                return (current, state, best, best_value), None

            return jax.lax.scan(update_step, carry, None, length=count)[0]
        return run

    adam_stages = []
    for lr, length in phases:
        rate = optax.cosine_decay_schedule(lr, length, alpha=0.02) if cosine_decay else lr
        optimizer = optax.adam(rate, b1=0.9, b2=0.999, eps=adam_epsilon)
        adam_stages.append((lr, length, optimizer, adam_block(optimizer)))

    lbfgs = optax.lbfgs(memory_size=20)

    @partial(jax.jit, static_argnames=('count',))
    def lbfgs_block(carry, visibility, count):
        # A positive scale affects line-search tolerances, not the unscaled best loss.
        def objective(current):
            return lbfgs_scale * loss(current, visibility)

        value_and_grad = optax.value_and_grad_from_state(objective)

        def update_step(carry, _):
            current, state, best, best_value = carry
            value, grad = value_and_grad(current, state=state)
            update, state = lbfgs.update(grad, state, current, value=value, grad=grad,
                                         value_fn=objective)
            current = optax.apply_updates(current, update)
            best, best_value = retain(best, best_value, current, visibility)
            return (current, state, best, best_value), None

        return jax.lax.scan(update_step, carry, None, length=count)[0]

    def run_stage(best, best_value, visibility, optimizer, run, budget):
        carry = (best, optimizer.init(best), best, best_value)
        used = 0
        while used < budget:
            count = min(chunk_size, budget - used)
            carry = run(carry, visibility, count)
            used += count
            if float(carry[3]) <= loss_goal:
                break
        return carry[2], carry[3], used

    def fit_at(p, *, seed=42, params=None):
        if not np.isfinite(p) or not 0 <= p <= 1:
            raise ValueError('Visibility must be finite and in [0,1]')
        start = time.perf_counter()
        visibility = jnp.asarray(p, dtype=jnp.float64)
        best = model.random_parameters(seed) if params is None else params
        if not bool(model.valid(best)):
            raise ValueError('Initial parameters contain invalid/zero factors')
        best_value = loss(best, visibility)
        if not np.isfinite(float(best_value)):
            raise ValueError('Initial loss is not finite')
        history = []
        steps_done = 0

        for phase, (lr, length, optimizer, run) in enumerate(adam_stages):
            best, best_value, used = run_stage(best, best_value, visibility, optimizer, run, length)
            steps_done += used
            history.append(dict(optimizer='Adam', phase=phase, steps=used, learning_rate=lr,
                                loss=float(best_value), residual=math.sqrt(float(best_value)/model.d)))
            if float(best_value) <= loss_goal:
                break

        if lbfgs_steps and float(best_value) > loss_goal:
            best, best_value, used = run_stage(best, best_value, visibility, lbfgs,
                                               lbfgs_block, lbfgs_steps)
            steps_done += used
            history.append(dict(optimizer='L-BFGS', steps=used, loss=float(best_value),
                                residual=math.sqrt(float(best_value)/model.d)))

        residual = math.sqrt(float(best_value)/model.d)
        return best, dict(p_test=float(p), loss=float(best_value), residual_frobenius=residual,
            fitting_accuracy_reached=residual <= residual_goal, seed=int(seed), steps=steps_done,
            elapsed_seconds=time.perf_counter()-start, history=history,
            settings=dict(phases=[list(x) for x in phases], lbfgs_steps=lbfgs_steps,
                          residual_goal=residual_goal, adam_epsilon=adam_epsilon,
                          adam_beta1=0.9, adam_beta2=0.999, cosine_decay=cosine_decay,
                          lbfgs_memory=20, lbfgs_scale=lbfgs_scale, chunk_size=chunk_size),
            versions=dict(jax=jax.__version__, optax=optax.__version__, numpy=np.__version__),
            meaning='Numerical fit only; certification requires independent saved-record enclosure')

    return fit_at


def fit(model, p, seed=42, phases=DEFAULT_PHASES, lbfgs_steps=0, params=None,
        residual_goal=1e-10, adam_epsilon=1e-14, cosine_decay=True, chunk_size=100,
        lbfgs_scale=1.0):
    """Fit a single trial visibility with fresh optimizer state."""
    start = time.perf_counter()
    fitter = make_fitter(model, phases=phases, lbfgs_steps=lbfgs_steps,
                         residual_goal=residual_goal, adam_epsilon=adam_epsilon,
                         cosine_decay=cosine_decay, chunk_size=chunk_size,
                         lbfgs_scale=lbfgs_scale)
    best, report = fitter(p, seed=seed, params=params)
    report['elapsed_seconds'] = time.perf_counter() - start
    return best, report
