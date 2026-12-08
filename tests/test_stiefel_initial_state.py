"""Regression checks for the Stiefel polar retraction and initial-state adjoints."""

import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from jmode.core.euler import Euler
from jmode.core.flax_parametrized_ode import NeuralManifoldParameters, NeuralParametrizedODE
from jmode.manifolds.stiefel import Stiefel
from jmode.models.demo_stiefel_ode import ParametrizedStiefelODEDemo
from jmode.models.stiefel_lyapunov_ring_oscillator import StiefelWithState


class ZeroField(nnx.Module):
    def __call__(self, state):
        return jnp.zeros_like(state)


def reference_at_frame(q, v):
    return v - q @ ((q.T @ v + v.T @ q) / 2)


class StiefelInitialStateTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(jax.enable_x64())
        self.frame = jnp.eye(4, 2)
        self.direction = jnp.array([[.3, -.5], [1.2, .7], [-.2, .4], [.1, -.8]])
        self.manifold = Stiefel(self.frame.shape, jnp.ones(2))

    def test_polar_derivatives_at_an_orthonormal_frame(self):
        q, direction = self.frame, self.direction
        expected = reference_at_frame(q, direction)
        point, derivative = jax.jvp(self.manifold.approx_nearest, (q,), (direction,))
        np.testing.assert_allclose(point, q, atol=1e-14)
        np.testing.assert_allclose(derivative, expected, atol=1e-14)

        explicit_point, explicit_derivative = self.manifold.d_approx_nearest(q, direction)
        np.testing.assert_allclose(explicit_point, q, atol=1e-14)
        np.testing.assert_allclose(explicit_derivative, expected, atol=1e-14)
        np.testing.assert_allclose(self.manifold.d_approx_nearest_T(q, direction), expected, atol=1e-14)

    def test_polar_derivatives_at_a_general_full_rank_matrix(self):
        q = self.frame + 0.2 * self.direction
        direction = self.direction
        cotangent = jnp.flip(direction, axis=0)

        def independent_polar(matrix):
            left, _, right_t = np.linalg.svd(matrix, full_matrices=False)
            return left @ right_t

        eps = 2e-6
        centered = (independent_polar(q + eps * direction)
                    - independent_polar(q - eps * direction)) / (2 * eps)
        point, derivative = self.manifold.d_approx_nearest(q, direction)
        np.testing.assert_allclose(point, independent_polar(q), atol=1e-14)
        np.testing.assert_allclose(derivative, centered, rtol=1e-7, atol=1e-9)
        pullback = self.manifold.d_approx_nearest_T(q, cotangent)
        np.testing.assert_allclose(jnp.vdot(pullback, direction), jnp.vdot(cotangent, centered),
                                   rtol=1e-7, atol=1e-9)

    def test_augmented_stiefel_keeps_the_state_column_in_its_derivatives(self):
        q = jnp.column_stack((jnp.arange(4.), self.frame))
        direction = jnp.column_stack((jnp.ones(4), self.direction))
        manifold = StiefelWithState(self.frame.shape, jnp.ones(2))
        expected = jnp.column_stack((direction[:, 0], reference_at_frame(self.frame, self.direction)))
        _, derivative = manifold.d_approx_nearest(q, direction)
        np.testing.assert_allclose(derivative, expected, atol=1e-14)
        np.testing.assert_allclose(manifold.d_approx_nearest_T(q, direction), expected, atol=1e-14)

    def test_generic_neural_initial_state_gradient(self):
        ode = NeuralParametrizedODE(self.manifold, Euler, [self.frame])
        params = NeuralManifoldParameters(ZeroField(), self.manifold)
        expected = reference_at_frame(self.frame, self.direction)

        def terminal(t, state, alp):
            return jnp.vdot(state, self.direction), self.direction, jax.tree.map(jnp.zeros_like, alp)

        for stored in (False, True):
            with self.subTest(stored=stored):
                result = ode.adjoint_gradient(params, None, terminal, jnp.array([0., .1]), 8,
                                              store_trajectory=stored)
                np.testing.assert_allclose(result[2], jnp.vdot(self.frame, self.direction), atol=1e-14)
                np.testing.assert_allclose(result[-1].a_x_0[...], expected, atol=1e-14)

    def test_demo_initial_state_derivatives(self):
        demo = ParametrizedStiefelODEDemo(self.manifold, Euler, [])
        split = 4 * self.frame.size - 2
        alpha = jnp.zeros(split + self.frame.size)
        direction = jnp.concatenate((jnp.ones(split), self.direction.ravel()))
        expected = reference_at_frame(self.frame, self.direction)
        point, derivative = demo.da_x_0(alpha, direction)
        np.testing.assert_allclose(point, self.frame, atol=1e-14)
        np.testing.assert_allclose(derivative, expected, atol=1e-14)
        pullback = demo.da_x_0_T(alpha, self.direction)
        np.testing.assert_array_equal(pullback[:split], 0.)
        np.testing.assert_allclose(pullback[split:].reshape(self.frame.shape), expected, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
