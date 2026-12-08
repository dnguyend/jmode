"""Regression checks for initial frames and the Section 7 Lyapunov objective."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from examples.lyapunov_exponents import run_ring_oscillator_section7 as section7
from jmode.core.rk4 import RK4
from jmode.manifolds.stiefel import Stiefel
from jmode.models.stiefel_lyapunov_exponent import StiefelLEODEBase


class DiagonalODE(StiefelLEODEBase):
    def Ax(self, t, x, rates):
        return rates[:, None] * x


class LyapunovDefaultsTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(jax.enable_x64())

    def test_seeded_frame_recovers_the_leading_diagonal_rate(self):
        manifold = Stiefel((3, 1), jnp.ones(2))
        rates = jnp.array([-2., 1., 3.])
        ode = DiagonalODE(manifold, RK4, ())
        frame = ode.x_0(rates)
        np.testing.assert_array_equal(frame, DiagonalODE(manifold, RK4, ()).x_0(rates))
        np.testing.assert_allclose(frame.T @ frame, jnp.eye(1), atol=1e-14)

        ts = jnp.linspace(0., 8., 801)

        def measured_rate(problem):
            def path(t, state, alp):
                return jnp.diag(problem.bfun(t, state, alp))

            def terminal(t, state, alp):
                return 0., jnp.zeros_like(state), jnp.zeros_like(alp)

            result = problem.integrate(rates, path, terminal, ts, 12, "simpson", path_reduce=jnp.sum)
            return result[-1] / ts[-1]

        exact_rate = jnp.log(jnp.linalg.norm(frame[:, 0] * jnp.exp(ts[-1] * rates))) / ts[-1]
        rate = measured_rate(ode)
        self.assertGreater(float(rate), 2.5)
        np.testing.assert_allclose(rate, exact_rate, rtol=0, atol=1e-7)
        coordinate = DiagonalODE(manifold, RK4, (), initial_frame=jnp.eye(3, 1))
        np.testing.assert_allclose(measured_rate(coordinate), -2., rtol=0, atol=1e-13)

    def test_section7_uses_integrated_rates_and_grid_duration(self):
        ode, x0, path, terminal = section7.create_problem()
        damping = jnp.asarray(section7.BASELINE_DAMPING)
        grid = jnp.linspace(2., 3.24, 63)
        reducer = section7.make_rate_reducer(grid)

        def integrate(d):
            return ode.integrate((d, x0), path, terminal, grid, section7.N_INNER,
                                 "simpson", path_reduce=reducer)

        _, _, integrals, cost = integrate(damping)
        rates = integrals / (grid[-1] - grid[0])
        weights = jnp.asarray(section7.LYAPUNOV_WEIGHTS)
        np.testing.assert_allclose(cost, weights @ jnp.maximum(rates, 0.0), atol=1e-13)
        np.testing.assert_allclose(cost, 0.3562898559932264, rtol=0, atol=1e-10)

        measure = section7.full_trajectory(ode, path, terminal, grid, path_reduce=reducer)
        measured_cost, stiefel_rates, qr_rates, _ = measure(damping, x0)
        np.testing.assert_allclose(measured_cost, cost, rtol=0, atol=1e-13)
        np.testing.assert_allclose(stiefel_rates, rates, rtol=0, atol=1e-13)
        np.testing.assert_allclose(qr_rates, rates, rtol=0, atol=1e-5)

        direction = jnp.array([1., -1., 0., 0., 0.])
        _, jvp = jax.jvp(lambda d: integrate(d)[-1], (damping,), (direction,))
        adjoint = ode.adjoint_gradient((damping, x0), path, terminal, grid, section7.N_INNER,
                                       "simpson", path_reduce=reducer)
        np.testing.assert_allclose(adjoint[4], cost, rtol=0, atol=1e-13)
        np.testing.assert_allclose(adjoint[-1][0] @ direction, jvp, rtol=1e-8, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
