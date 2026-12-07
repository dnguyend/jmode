"""Check forward and adjoint results across ODEs, integrators, and quadrature rules.

Run from the repo root with PYTHONPATH=. python tests/compare_ode_quadrature.py.
To add an ODE, register a factory that returns the solver and a parameter
vector for the shared test payoffs.
"""

import jax
import jax.numpy as jnp
import numpy as np

from jmode.core.euler import Euler
from jmode.core.mid_point import ImplicitMidPoint
from jmode.core.quadrature import INTEGRATION_WEIGHT_METHODS, integration_weights
from jmode.core.rk4 import RK4
from jmode.manifolds.full_matrix import FullMatrix
from jmode.manifolds.stiefel import Stiefel
from jmode.models.demo_stiefel_ode import ParametrizedStiefelODEDemo
from jmode.models.demo_unconstrained_ode import ParametrizedFullMatrixODEDemo


def demo_parameters(shape):
    n, p = shape
    return 0.15 * jax.random.normal(jax.random.key(8), (5 * n * p - 2,))


def stiefel_case(integrator):
    manifold = Stiefel((5, 3), jnp.array([1.0, 0.7]))
    ode = ParametrizedStiefelODEDemo(manifold, integrator, [])
    ode.F_ymu_tol = 1e-13
    return ode, demo_parameters(manifold.shape)


def full_matrix_case(integrator):
    manifold = FullMatrix((4, 2))
    ode = ParametrizedFullMatrixODEDemo(manifold, integrator, [])
    return ode, demo_parameters(manifold.shape)


ODE_CASES = (stiefel_case, full_matrix_case)
INTEGRATORS = (ImplicitMidPoint, Euler, RK4)


def payoff_with_gradients(payoff):
    value_and_grad = jax.value_and_grad(payoff, argnums=(1, 2))

    def evaluate(t, x, alp):
        value, (dx, dalp) = value_and_grad(t, x, alp)
        return value, dx, dalp

    return evaluate


@payoff_with_gradients
def path_payoff(t, x, alp):
    return (1 + t**2) * jnp.sum(x[1]) + 0.2 * alp[1] * x[0, 0]


@payoff_with_gradients
def final_payoff(t, x, alp):
    return jnp.sum(x[2] ** 2) + 0.1 * alp[3] ** 2


def assert_close(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11,
                               equal_nan=False, err_msg=label)


def assert_results(actual, expected, label):
    for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
        assert_close(a, b, f"{label}, return value {i}")


def compare_forward_and_adjoint(ode, alp, payoff, ts, n_inner, rule, label):
    forward = ode.integrate(alp, payoff, final_payoff, ts, n_inner, quadrature=rule)
    adjoint = ode.adjoint_gradient(alp, payoff, final_payoff, ts, n_inner, quadrature=rule)
    assert_results(adjoint[1:5], forward, f"{label}, forward versus adjoint")
    stored_adjoint = ode.adjoint_gradient(
        alp, payoff, final_payoff, ts, n_inner, quadrature=rule, store_trajectory=True)
    assert_results(stored_adjoint, adjoint, f"{label}, stored versus checkpointed adjoint")

    def objective(params):
        return ode.integrate(params, payoff, final_payoff, ts, n_inner, quadrature=rule)[-1]

    expected_gradient = jax.jacfwd(objective)(alp)
    assert_close(adjoint[-1], expected_gradient, f"{label}, adjoint versus JAX")
    error = float(jnp.max(jnp.abs(adjoint[-1] - expected_gradient)))
    return forward, error


def compare_case(ode, alp, label):
    ts = jnp.linspace(0.2, 0.7, 13)
    n_inner = 16
    n_steps = len(ts) - 1
    initial = ode.x_0(alp)
    saved = ode.forward_segment(
        ts, initial, initial, ode.initialize_mu(), alp, n_inner,
        initially_saved=tuple(range(1, len(ts))),
    )
    payoffs = jax.vmap(lambda t, x: path_payoff(t, x, alp)[0])(
        ts, jnp.stack([saved[i][0] for i in range(len(ts))]),
    )

    for rule in INTEGRATION_WEIGHT_METHODS:
        case = f"{label}, {rule}, with path payoff"
        forward, error = compare_forward_and_adjoint(
            ode, alp, path_payoff, ts, n_inner, rule, case)
        weights = integration_weights(n_steps, ts[0], ts[-1], method=rule)
        assert_close(forward[2], weights @ payoffs, f"{case}, weighted path sum")
        print(f"{case} | path sum {float(forward[2]):.9f} | gradient error {error:.2e}")

    case = f"{label}, terminal payoff only"
    forward, error = compare_forward_and_adjoint(ode, alp, None, ts, n_inner, "right", case)
    assert_close(forward[2], 0.0, f"{case}, path sum")
    print(f"{case} | gradient error {error:.2e}")


def compare_reduced_path(ode, alp, label):
    ts = jnp.linspace(0.2, 0.7, 13)
    horizon = ts[-1] - ts[0]
    n_inner = 16

    def vector_payoff(t, x, params):
        value = (1 + t**2) * jnp.sum(x[1]) + 0.2 * params[1] * x[0, 0]
        return jnp.stack((2 + value, -2 + value, 3 - 0.5 * value))

    def reduce_path(integrals):
        return jax.nn.relu(integrals / horizon).sum()

    initial = ode.x_0(alp)
    saved = ode.forward_segment(
        ts, initial, initial, ode.initialize_mu(), alp, n_inner,
        initially_saved=tuple(range(1, len(ts))),
    )
    payoffs = jax.vmap(lambda t, x: vector_payoff(t, x, alp))(
        ts, jnp.stack([saved[i][0] for i in range(len(ts))]),
    )
    for rule in ("right", "simpson"):
        case = f"{label}, {rule}, reduced vector payoff"
        weights = integration_weights(len(ts) - 1, ts[0], ts[-1], method=rule)
        expected_integrals = weights @ payoffs
        assert expected_integrals[0] > 0 and expected_integrals[1] < 0 and expected_integrals[2] > 0

        def forward(params):
            return ode.integrate(params, vector_payoff, final_payoff, ts, n_inner,
                                 quadrature=rule, path_reduce=reduce_path)

        result = forward(alp)
        assert_close(result[2], expected_integrals, f"{case}, separate integrals")
        assert_close(result[3], result[1] + reduce_path(expected_integrals), f"{case}, objective")
        expected_gradient = jax.jacfwd(lambda params: forward(params)[-1])(alp)
        for store in (False, True):
            adjoint = ode.adjoint_gradient(alp, vector_payoff, final_payoff, ts, n_inner,
                                          quadrature=rule, store_trajectory=store,
                                          path_reduce=reduce_path)
            assert_results(adjoint[1:5], result, f"{case}, store_trajectory={store}")
            assert_close(adjoint[-1], expected_gradient, f"{case}, gradient versus JAX")
        print(f"{case} | integrals {expected_integrals}")


def main():
    jax.config.update("jax_enable_x64", True)
    for create_case in ODE_CASES:
        for integrator in INTEGRATORS:
            ode, alp = create_case(integrator)
            label = f"{type(ode).__name__} / {integrator.__name__}"
            compare_case(ode, alp, label)
        ode, alp = create_case(RK4)
        compare_reduced_path(ode, alp, type(ode).__name__)
    print("All ODE quadrature comparisons passed.")


if __name__ == "__main__":
    main()
