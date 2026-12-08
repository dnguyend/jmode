"""Compare the legacy Euler payoff with the shared right-rule integration."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from jmode.core.euler import Euler
from jmode.core.unconstrained_parametrized_ode import UnconstrainedParametrizedODE


class ScalarODE(UnconstrainedParametrizedODE):
    def x_0(self, alpha):
        return jnp.zeros_like(alpha)

    def vector_field(self, t, x, alpha):
        intercept, slope = self.static_pars
        return (intercept + slope * t) * alpha


class LegacyEulerPayoffTests(unittest.TestCase):
    def test_payoff_time_matches_the_updated_state_and_tangent(self):
        def legacy_path(t, x, alpha, dx, dalpha):
            return t * x, t * dx, jnp.zeros_like(alpha)

        def legacy_terminal(x, alpha, dx, dalpha):
            return jnp.zeros_like(x), jnp.zeros_like(dx), jnp.zeros_like(dalpha)

        def path(t, x, alpha):
            return t * x, t, jnp.zeros_like(alpha)

        def terminal(t, x, alpha):
            return jnp.zeros_like(x), jnp.zeros_like(x), jnp.zeros_like(alpha)

        with jax.enable_x64():
            alpha = jnp.array(1.)
            times = jnp.array([0., .5, 1.])
            # The second field depends on time and still requires left-node Euler updates.
            for coefficients, expected in (((1., 0.), .625), ((0., 1.), .125)):
                with self.subTest(field=coefficients):
                    ode = ScalarODE(None, Euler, coefficients)
                    legacy = ode.retractive_euler(alpha, jnp.ones_like(alpha), legacy_path,
                                                  legacy_terminal, [1., 2])
                    forward = ode.integrate(alpha, path, terminal, times, 1, quadrature="right")
                    adjoint = ode.adjoint_gradient(alpha, path, terminal, times, 1, quadrature="right")
                    np.testing.assert_allclose(legacy[2], forward[0], rtol=0, atol=1e-14)
                    np.testing.assert_allclose([legacy[0], legacy[-1], forward[-1], adjoint[-1]],
                                               expected, rtol=0, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
