"""Regression checks for circular linkage metadata and initial-state derivatives."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from jmode.core.euler import Euler
from jmode.core.parametrized_ode import ParametrizedODE
from jmode.manifolds.linkage import TangentCircularLinkage
from jmode.models.linkage_landing import CircularLinkageLanding


class LinkageInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(jax.enable_x64())
        self.position = jnp.array([[0., 1., .4], [0., 0., 1.], [0., 0., .2]])
        self.manifold = TangentCircularLinkage(self.position, jnp.array([.6, 1.3, 2.1]))
        zero = jnp.zeros_like(self.position)
        self.ode = CircularLinkageLanding(self.manifold, Euler, (self.position, zero, zero))
        self.alpha = jnp.zeros((9, 3))

    def test_metadata_matches_regular_constraint_jacobians(self):
        cases = (
            (self.manifold.base, self.position, (3,), 6),
            (self.manifold, self.ode.x_0(self.alpha), (2, 3), 12),
        )
        for manifold, point, expected_shape, expected_dim in cases:
            with self.subTest(manifold=type(manifold).__name__):
                residual = manifold.constraint(point)
                jacobian = jax.jacfwd(manifold.constraint)(point).reshape(residual.size, point.size)
                rank = np.linalg.matrix_rank(jacobian)
                self.assertEqual(rank, residual.size)
                self.assertEqual(manifold.coshape, expected_shape)
                self.assertEqual(residual.shape, expected_shape)
                self.assertEqual(manifold.dim, expected_dim)
                self.assertEqual(manifold.dim, point.size - rank)
                generic = ParametrizedODE(manifold, Euler, ())
                np.testing.assert_array_equal(generic.initialize_mu(), jnp.zeros(expected_shape))

        np.testing.assert_array_equal(self.ode.initialize_mu(), jnp.zeros((2, 3)))

    def test_landing_returns_initial_state_and_tangent(self):
        direction = jnp.arange(self.alpha.size, dtype=self.alpha.dtype).reshape(self.alpha.shape) / 50
        expected_state, expected_derivative = jax.jvp(self.ode.x_0, (self.alpha,), (direction,))
        state, derivative = self.ode.da_x_0(self.alpha, direction)
        np.testing.assert_allclose(state, expected_state, rtol=0, atol=1e-14)
        np.testing.assert_allclose(derivative, expected_derivative, rtol=0, atol=1e-14)

        covector = jnp.arange(state.size, dtype=state.dtype).reshape(state.shape) / 17
        pullback = self.ode.da_x_0_T(self.alpha, covector)
        np.testing.assert_allclose(jnp.vdot(pullback, direction), jnp.vdot(covector, derivative),
                                   rtol=0, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
