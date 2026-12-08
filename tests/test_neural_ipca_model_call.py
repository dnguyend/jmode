"""Regression check for calling an IPCA network after in-place updates."""

import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from jmode.core.euler import Euler
from jmode.manifolds.factor import Factor
from jmode.models.neural_ipca_ode import NeuralIpcaODE, aMLP, aMLPManifoldParameters


class NeuralIPCAModelCallTests(unittest.TestCase):
    def test_same_instance_uses_updated_weights_and_biases(self):
        with jax.enable_x64():
            manifold = Factor((3, 1), jnp.ones(3))
            model = aMLP(manifold, rngs=nnx.Rngs(3), dtype=jnp.float64)
            state = jnp.array([[.6], [.8], [1.]])
            params = aMLPManifoldParameters(model, manifold)
            params.set_x_eta_0(state, jnp.zeros((1, 1)))
            ode = NeuralIpcaODE(manifold, Euler, ())

            before = model(state)
            self.assertGreater(abs(float(before[0])), 1e-3)
            np.testing.assert_allclose(ode.vector_field(0., state, params)[-1], before, atol=1e-14)

            model.set_zero()
            np.testing.assert_array_equal(model(state), [0.])
            np.testing.assert_array_equal(ode.vector_field(0., state, params)[-1], [0.])

            model.linear3.bias[...] = jnp.array([0., 0., 2.])
            np.testing.assert_array_equal(model(state), [2.])
            np.testing.assert_array_equal(ode.vector_field(0., state, params)[-1], [2.])


if __name__ == "__main__":
    unittest.main()
