"""Run with PYTHONPATH=. python examples/lyapunov_exponents/test_stiefel_lyapunov_dj.py."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from jmode.core.rk4 import RK4
from jmode.manifolds.stiefel import Stiefel
from jmode.models.stiefel_lyapunov_DJ import StiefelLyapunovDJODE


def test_stiefel_lyapunov_dj():
    jax.config.update("jax_enable_x64", True)
    n, p = 20, 6
    t_final = 4000.0
    n_steps = 4000
    n_inner = 12
    ts = jnp.linspace(0.0, t_final, n_steps + 1)

    rng = np.random.default_rng(7)
    jpar = 0.02 * rng.normal(size=(n - p, p))
    man = Stiefel((n, p), jnp.array([1.0, 0.5]))
    ode = StiefelLyapunovDJODE(man, RK4, (jnp.asarray(jpar),), initial_frame=jnp.eye(n, p))
    alp = jnp.asarray(0.2 * rng.normal(size=p))

    def positive_diagonal_payoff(t, x, alp):
        diagonal = jnp.diag(ode.bfun(t, x, alp))
        return jnp.maximum(diagonal, 0.0).sum()

    payoff_and_grad = jax.jit(jax.value_and_grad(positive_diagonal_payoff, argnums=(1, 2)))

    def path_payoff(t, x, alp):
        value, (dx, dalp) = payoff_and_grad(t, x, alp)
        return value, dx, dalp

    def terminal_payoff(t, x, alp):
        return jnp.zeros((), dtype=x.dtype), jnp.zeros_like(x), jnp.zeros_like(alp)

    def integrate(params):
        return ode.integrate(params, path_payoff, terminal_payoff, ts, n_inner)

    x_final, terminal, path_sum, objective = integrate(alp)
    adjoint = ode.adjoint_gradient(alp, path_payoff, terminal_payoff, ts, n_inner)
    autodiff = jax.jacfwd(lambda params: integrate(params)[-1])(alp)

    # In the exact rotating frame, the diagonal of B is constant in time
    # and equals the first p entries of (1 + ||alp||^2) * D0.
    skew = np.block([
        [np.zeros((p, p)), -jpar.T],
        [jpar, np.zeros((n - p, n - p))],
    ])
    x_exact = expm(t_final * skew) @ np.eye(n, p)
    positive_d0_sum = np.maximum((3.0 - np.arange(1, p + 1)) / n, 0.0).sum()
    exact_minimum = t_final * positive_d0_sum
    exact_cost = exact_minimum * (1.0 + float(alp @ alp))
    exact_gradient = 2.0 * exact_minimum * alp

    b_final = ode.bfun(t_final, x_final, alp)
    np.testing.assert_allclose(jnp.tril(b_final, -1), 0.0, rtol=0, atol=1e-12)
    # The exact diagonal can contain zeros.
    np.testing.assert_allclose(jnp.diag(b_final), jnp.diag(x_final.T @ ode.Ax(t_final, x_final, alp)),
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(x_final.T @ x_final, np.eye(p), rtol=0, atol=1e-12)
    np.testing.assert_allclose(x_final, x_exact, rtol=0, atol=1e-4)
    np.testing.assert_equal(float(terminal), 0.0)
    np.testing.assert_equal(float(objective), float(path_sum))
    np.testing.assert_allclose(path_sum, exact_cost, rtol=1e-9)
    np.testing.assert_allclose(adjoint[1], x_final, rtol=0, atol=1e-12)
    np.testing.assert_allclose(adjoint[2:5], (terminal, path_sum, objective), rtol=1e-12)
    np.testing.assert_allclose(adjoint[-1], autodiff, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(adjoint[-1], exact_gradient, rtol=1e-8)

    print(f"RK4 | n={n} | p={p} | t_final={t_final:g} | {n_steps} steps")
    print(f"Initial alp {np.asarray(alp)}")
    print(f"Path payoff {float(path_sum):.9f} | exact {exact_cost:.9f}")
    print(f"Terminal payoff {float(terminal):g}")
    print(f"Adjoint gradient {np.asarray(adjoint[-1])}")
    print(f"Max final-frame error {np.max(np.abs(x_final - x_exact)):.2e}")
    print(f"Max adjoint vs. forward AD error {np.max(np.abs(adjoint[-1] - autodiff)):.2e}")

    def mean_payoff_and_gradient(params):
        result = ode.adjoint_gradient(jnp.asarray(params), path_payoff, terminal_payoff, ts, n_inner)
        return float(result[4]) / t_final, np.asarray(result[-1]) / t_final

    print("Minimizing the path payoff with BFGS and the discrete adjoint.")
    result = minimize(mean_payoff_and_gradient, np.asarray(alp), method="BFGS",
                      jac=True, options={"gtol": 1e-8, "maxiter": 20})
    assert result.success, result.message
    np.testing.assert_allclose(result.x, np.zeros(p), rtol=0, atol=1e-6)
    best_payoff = result.fun * t_final
    np.testing.assert_allclose(best_payoff, exact_minimum, rtol=1e-8)
    print(f"BFGS converged in {result.nit} iterations")
    print(f"Optimal alp {result.x}")
    print(f"Optimized path payoff {best_payoff:.9f} | exact minimum {exact_minimum:.9f}")


if __name__ == "__main__":
    test_stiefel_lyapunov_dj()
