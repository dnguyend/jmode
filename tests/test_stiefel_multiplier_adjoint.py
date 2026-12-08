"""Regression checks for adjoints on the symmetric multiplier space."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from jmode.manifolds.stiefel import Stiefel
from jmode.models.stiefel_lyapunov_ring_oscillator import StiefelWithState


class StiefelMultiplierAdjointTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(jax.enable_x64())
        self.frame = jnp.eye(4, 2)
        self.covector = jnp.array([[.3, -.5], [1.2, .7], [-.2, .4], [.1, -.8]])
        self.direction = jnp.roll(self.covector, 1, axis=0)
        metric = jnp.ones(2)
        self.state_covector = jnp.array([1., -2., 3., 4.])
        self.cases = (
            (Stiefel(self.frame.shape, metric), self.frame, self.covector, self.direction),
            (StiefelWithState(self.frame.shape, metric),
             jnp.column_stack((jnp.arange(4.), self.frame)),
             jnp.column_stack((self.state_covector, self.covector)),
             jnp.column_stack((jnp.ones(4), self.direction))),
        )

    def test_normal_adjoint_and_its_derivative_return_symmetric_multipliers(self):
        expected = (self.frame.T @ self.covector + self.covector.T @ self.frame) / 4
        derivative = (self.direction.T @ self.covector + self.covector.T @ self.direction) / 4
        for manifold, state, covector, direction in self.cases:
            with self.subTest(manifold=type(manifold).__name__):
                actual = manifold.n_func_adj(state, covector)
                actual_derivative = manifold.d_n_func_adj(state, direction, covector)
                np.testing.assert_array_equal(actual, actual.T)
                np.testing.assert_array_equal(actual_derivative, actual_derivative.T)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
                np.testing.assert_allclose(actual_derivative, derivative, rtol=0, atol=1e-14)

    def test_block_inverse_transpose_returns_a_symmetric_multiplier(self):
        normal_adjoint = (self.frame.T @ self.covector + self.covector.T @ self.frame) / 4
        multiplier_rhs = jnp.array([[.7, -.4], [-.4, .1]])
        expected_multiplier = multiplier_rhs + normal_adjoint
        expected_frame = self.covector - 2 * self.frame @ expected_multiplier
        expected_states = (expected_frame, jnp.column_stack((self.state_covector, expected_frame)))

        for (manifold, state, covector, _), expected_state in zip(
                self.cases, expected_states, strict=True):
            with self.subTest(manifold=type(manifold).__name__):
                state_adj, multiplier = manifold.kpp_inv_adj(
                    state, jnp.zeros_like(multiplier_rhs), covector, multiplier_rhs)
                np.testing.assert_array_equal(multiplier, multiplier.T)
                np.testing.assert_allclose(multiplier, expected_multiplier, rtol=0, atol=1e-14)
                np.testing.assert_allclose(state_adj, expected_state, rtol=0, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
