"""Fit the fixed-state ring oscillator damping across several budgets."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import LinearConstraint, minimize

from jmode.core.rk4 import RK4
from jmode.manifolds.stiefel import Stiefel
from jmode.models.stiefel_lyapunov_ring_oscillator import StiefelLyapunovRingOscillatorODE


def lyapunov_weights(p):
    """Use the paper's weighting rule for a frame with p columns."""
    other_weight = 1 / (5 * p)
    return jnp.full(p, other_weight).at[0].set(1 - (p - 1) * other_weight)


def fit_damping_budgets(ode, ts, n_inner, budgets, proportions, *, trace_budget=None):
    """Minimize the weighted sum of positive finite-time exponents for each budget."""
    horizon = float(ts[-1] - ts[0])
    m = len(proportions)
    rate_weights = lyapunov_weights(ode.man.shape[1])

    def path_payoff(t, x, alp):
        return jnp.diag(ode.bfun(t, x, alp))

    def reduce_path(integrals):
        return rate_weights @ jax.nn.relu(integrals / horizon)

    def terminal_payoff(t, x, alp):
        return jnp.zeros((), dtype=x.dtype), jnp.zeros_like(x), jnp.zeros_like(alp)

    def integrate(alp):
        return ode.integrate(alp, path_payoff, terminal_payoff, ts, n_inner,
                             path_reduce=reduce_path)

    def objective(alp):
        return integrate(alp)[-1]

    def value_and_adjoint(alp):
        result = ode.adjoint_gradient(jnp.asarray(alp), path_payoff, terminal_payoff, ts, n_inner,
                                      path_reduce=reduce_path)
        return float(result[4]), np.asarray(result[-1])

    forward_gradient = jax.jit(jax.jacfwd(objective))
    forward_hessian = jax.jit(jax.jacfwd(forward_gradient))
    axes = np.eye(m)
    budget_tangent, _ = np.linalg.qr(axes[:, :-1] - axes[:, [-1]])

    fits = []
    for budget in budgets:
        initial_alp = budget * proportions
        initial_cost, initial_gradient = value_and_adjoint(initial_alp)
        initial_solution = integrate(initial_alp)
        initial_rates = np.asarray(initial_solution[2]) / horizon
        np.testing.assert_allclose(initial_cost, initial_solution[-1], rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(initial_cost, rate_weights @ np.maximum(initial_rates, 0), atol=1e-12)
        np.testing.assert_allclose(initial_gradient, forward_gradient(initial_alp),
                                   rtol=1e-8, atol=1e-10)

        cost_history = [initial_cost] if budget == trace_budget else None

        def record_iteration(damping):
            cost_history.append(float(objective(jnp.asarray(damping))))

        result = minimize(
            value_and_adjoint,
            np.asarray(initial_alp),
            method="SLSQP",
            jac=True,
            bounds=[(0.0, None)] * m,
            constraints=LinearConstraint(np.ones((1, m)), budget, budget),
            callback=record_iteration if cost_history is not None else None,
            options={"ftol": 1e-14, "maxiter": 100},
        )
        assert result.success, f"Budget {budget:g}: {result.message}"
        alp = jnp.asarray(result.x)
        cost, gradient = value_and_adjoint(alp)
        solution = integrate(alp)
        rates = np.asarray(solution[2]) / horizon

        assert np.all(result.x >= 0.0)
        np.testing.assert_allclose(result.x.sum(), budget, rtol=0, atol=1e-12)
        np.testing.assert_allclose(cost, solution[-1], rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(cost, rate_weights @ np.maximum(rates, 0), atol=1e-12)
        assert cost <= initial_cost + 1e-12

        positive = result.x > 1e-8 * budget
        at_kink = np.any(np.abs(rates) <= 1e-10)
        descent_slope = min_curvature = None
        if not at_kink:
            descent_slope = float(gradient[positive].max() - gradient.min())
            assert descent_slope <= 1e-7, f"Budget {budget:g}: descent slope {descent_slope:.3e}"
            if positive.all() and cost > 0.0:
                reduced_hessian = budget_tangent.T @ np.asarray(forward_hessian(alp)) @ budget_tangent
                min_curvature = float(np.linalg.eigvalsh(reduced_hessian)[0])
        fits.append(dict(budget=budget, initial_cost=initial_cost, cost=cost,
                         initial_rates=initial_rates, rates=rates, damping=result.x,
                         initial_gradient_norm=float(np.linalg.norm(initial_gradient)),
                         gradient_norm=float(np.linalg.norm(gradient)),
                         iterations=result.nit, interior=bool(positive.all()),
                         descent_slope=descent_slope, min_curvature=min_curvature,
                         cost_history=cost_history))
    return fits


def test_stiefel_lyapunov_ring_oscillator():
    jax.config.update("jax_enable_x64", True)
    m, p = 5, 2
    n = 2 * m + 2
    budgets = (0.05, 0.5, 1.0, 1.5, 1.75, 2.0, 2.5, 3.0)
    t_final = 3.0
    n_steps = 60
    n_inner = 12
    ts = jnp.linspace(0.0, t_final, n_steps + 1)

    man = Stiefel((n, p), jnp.array([1.0, 0.5]))
    ode = StiefelLyapunovRingOscillatorODE(man, RK4, (1.0, 1.0, 1.82, 4.0, m))
    custom_z = np.linspace(0.0, 0.1, n)
    np.testing.assert_array_equal(ode.initialize_z(custom_z), custom_z)
    z = ode.initialize_z()
    np.testing.assert_array_equal(z, np.r_[1.0, np.zeros(n - 1)])

    frame_key, damping_key = jax.random.split(jax.random.key(7))
    ode.x_0_base, _ = jnp.linalg.qr(jax.random.normal(frame_key, (n, p)))
    proportions = jax.random.uniform(damping_key, (m,), minval=0.5, maxval=1.5)
    proportions /= proportions.sum()

    fits = fit_damping_budgets(ode, ts, n_inner, budgets, proportions)
    print(f"RK4 / SLSQP | m={m} | p={p} | t_final={t_final:g}")
    for fit in fits:
        location = "interior" if fit["interior"] else "boundary"
        print(f"D={fit['budget']:g} | {location} | {fit['iterations']} iterations"
              f" | cost {fit['initial_cost']:.9f} -> {fit['cost']:.9f}"
              f" | grad norm {fit['initial_gradient_norm']:.3e} -> {fit['gradient_norm']:.3e}")
        print(f"  Initial rates {fit['initial_rates']} | fitted rates {fit['rates']}")
        print(f"  Fitted damping {fit['damping']}")
        if fit["descent_slope"] is not None:
            print(f"  Feasible descent slope {fit['descent_slope']:.3e}")
        if fit["min_curvature"] is not None:
            print(f"  Minimum curvature along the budget plane {fit['min_curvature']:.3e}")


if __name__ == "__main__":
    test_stiefel_lyapunov_ring_oscillator()
