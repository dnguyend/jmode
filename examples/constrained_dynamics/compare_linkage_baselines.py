"""Compare projected RK4, ambient RK4 and differentiation of the projection.

The geometry, controls and horizon are those of
compare_linkage_order.py. Run from the repository root with
PYTHONPATH=. python examples/constrained_dynamics/compare_linkage_baselines.py.
"""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from examples.constrained_dynamics.compare_linkage_adjoint import controls, make_case
from examples.constrained_dynamics.compare_linkage_order import (
    ADJOINT_RTOL, FORWARD_TOLERANCES, HORIZON, N_INNER, NODES,
    max_path_difference, terminal_payoff,
)
from jmode.core.mid_point import ImplicitMidPoint
from jmode.core.parametrized_ode import _initial_transpose_status
from jmode.core.rk4 import RK4
from jmode.models.linkage_landing import CircularLinkageLanding


STEP_COUNTS = (16, 64)
TRANSPOSE_TOLERANCES = (1e-3, 1e-5, 1e-7, 1e-9, 1e-11, ADJOINT_RTOL)
OUTPUT = (Path(__file__).resolve().parents[2] / "output" / "constrained_dynamics"
          / "adjoint_baselines_discrete")


def run(output=OUTPUT):
    jax.config.update("jax_enable_x64", True)
    manifold, static_parameters, target, params, _ = make_case(NODES)
    ode = CircularLinkageLanding(manifold, RK4, static_parameters)
    payoff = terminal_payoff(target)
    control, pullback = jax.vjp(lambda p: controls(p, HORIZON), params)
    constraint_residual = jax.jit(lambda states: jnp.max(
        jnp.abs(jax.vmap(manifold.constraint)(states))))

    def projected_objective(ode, parameters, ts):
        # Use the same forward grid routine as integrate, keeping the inner
        # iteration count static so reverse-mode AD can traverse the loops.
        alp = controls(parameters, HORIZON)
        x0 = ode.x_0(alp)
        final, _, (states, multipliers), status = ode._forward_grid(
            x0, alp, None, ts, N_INNER, jnp.zeros_like(ts), False,
            store_trajectory=True, path_reduce=None,
            forward_tolerances=FORWARD_TOLERANCES)
        return payoff(ts[-1], final, alp)[0], (jnp.concatenate((x0[None], states)),
                                               multipliers, status)

    def ambient_objective(parameters, ts):
        alp = controls(parameters, HORIZON)
        x0 = ode.x_0(alp)

        def step(x, times):
            t0, t1 = times
            h = t1 - t0
            y = x + h * ode.ambient_integrator.K(t0, h, x, x, alp)
            return y, y

        final, states = jax.lax.scan(step, x0, (ts[:-1], ts[1:]))
        return payoff(ts[-1], final, alp)[0], jnp.concatenate((x0[None], states))

    projected_ad = jax.jit(jax.value_and_grad(projected_objective, argnums=1, has_aux=True),
                           static_argnums=(0,))
    ambient_ad = jax.jit(jax.value_and_grad(ambient_objective, has_aux=True))

    @jax.jit(static_argnums=(0,))
    def trace_adjoint(ode, ts, states, multipliers, rtol):
        _, terminal_covector, direct = payoff(ts[-1], states[-1], control)
        zero = jnp.zeros_like(control)
        carry = (terminal_covector, jnp.zeros((), dtype=states.dtype), zero, zero,
                 _initial_transpose_status(ts, states[0], N_INNER, rtol))

        def step(carry, data):
            i, t0, t1, x0, x1, mu = data
            carry = ode._adjoint_step(carry, x0, x1, mu, i, t0, t1, jnp.zeros(()),
                                      control, N_INNER, None, adjoint_rtol=rtol)
            status = carry[-1]
            return carry, (status.relative_residual, status.iterations, status.ok)

        carry, (residuals, iterations, ok) = jax.lax.scan(
            step, carry, (jnp.arange(1, len(ts), dtype=jnp.int32), ts[:-1], ts[1:],
                          states[:-1], states[1:], multipliers), reverse=True)
        gradient = direct + carry[2] + carry[3] + ode.da_x_0_T(control, carry[0])
        return pullback(gradient)[0], jnp.max(residuals), jnp.max(iterations), jnp.all(ok)

    def implicit_gradient(ode, ts, rtol):
        result, status = ode.adjoint_gradient_with_status(
            control, None, payoff, ts, N_INNER, "simpson", store_trajectory=True,
            forward_tolerances=FORWARD_TOLERANCES, adjoint_rtol=rtol)
        status.raise_if_failed()
        return pullback(result[-1])[0]

    comparisons, tolerance_sweep = [], []
    for steps in STEP_COUNTS:
        ts = jnp.linspace(0.0, HORIZON, steps + 1)
        (value, (states, multipliers, status)), unrolled_gradient = projected_ad(ode, params, ts)
        status.raise_if_failed()
        (ambient_value, ambient_states), ambient_gradient = ambient_ad(params, ts)
        gradient = implicit_gradient(ode, ts, ADJOINT_RTOL)
        integrated, (public_states, _) = ode.integrate(
            control, None, payoff, ts, N_INNER, "simpson", store_trajectory=True,
            forward_tolerances=FORWARD_TOLERANCES)
        np.testing.assert_allclose(states[1:], public_states, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(value, integrated[-1], rtol=1e-12, atol=1e-12)
        gradient_norm = np.linalg.norm(unrolled_gradient)
        row = dict(steps=steps, h=HORIZON / steps,
                   ambient_cost=float(ambient_value), projected_cost=float(value),
                   ambient_constraint_residual=float(constraint_residual(ambient_states)),
                   projected_constraint_residual=float(constraint_residual(states)),
                   state_difference=max_path_difference(ambient_states, states),
                   relative_gradient_difference=float(np.linalg.norm(ambient_gradient - unrolled_gradient)
                                                      / gradient_norm),
                   relative_adjoint_ad_difference=float(np.linalg.norm(gradient - unrolled_gradient)
                                                        / gradient_norm))
        comparisons.append(row)
        print(row, flush=True)

    # Implicit midpoint has a nontrivial transpose iteration in this example,
    # whereas RK4 satisfies the transpose tolerance almost at roundoff already.
    midpoint = CircularLinkageLanding(manifold, ImplicitMidPoint, static_parameters)
    ts = jnp.linspace(0.0, HORIZON, 9)
    (_, (states, multipliers, status)), unrolled_gradient = projected_ad(midpoint, params, ts)
    status.raise_if_failed()
    for tolerance in TRANSPOSE_TOLERANCES:
        traced, residual, iterations, ok = trace_adjoint(midpoint, ts, states, multipliers, tolerance)
        if not bool(ok):
            raise RuntimeError(f"Transpose solve failed for tolerance {tolerance:g}")
        checked = implicit_gradient(midpoint, ts, tolerance)
        np.testing.assert_allclose(traced, checked, rtol=2e-11, atol=2e-11)
        row = dict(rtol=tolerance, max_relative_residual=float(residual),
                   max_iterations=int(iterations),
                   relative_gradient_difference=float(np.linalg.norm(checked - unrolled_gradient)
                                                      / np.linalg.norm(unrolled_gradient)))
        tolerance_sweep.append(row)
        print(row, flush=True)

    output.mkdir(parents=True, exist_ok=True)
    result = dict(nodes=NODES, horizon=HORIZON, n_inner=N_INNER,
                  forward_tolerances=list(FORWARD_TOLERANCES),
                  comparison="Ambient and projected RK4 on the same time grid",
                  comparisons=comparisons,
                  tolerance_integrator="Implicit midpoint",
                  tolerance_step_size=float(ts[1] - ts[0]), tolerance_sweep=tolerance_sweep)
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    run()
