"""Regression checks for the Neural IPCA Grassmann transport."""

import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from examples.neural_ipca.generate_neural_ipca_data import _compiled_full_history_adjoint
from examples.neural_ipca.neural_ipca_fit import loss_fn, loss_nograd
from jmode.core.euler import Euler
from jmode.manifolds.factor import Factor
from jmode.models.neural_ipca_ode import NeuralIpcaODE, aMLP, aMLPManifoldParameters
from jmode.utils.flax_utils import dot_pytree


def repeated_spectrum_problem():
    manifold = Factor((6, 2), jnp.array([1.2, 0.65, 1.4]))
    ode = NeuralIpcaODE(manifold, Euler, ())
    model = aMLP(manifold, rngs=nnx.Rngs(3), dtype=jnp.float64)
    params = aMLPManifoldParameters(model, manifold)
    eye = jnp.eye(2)
    initial = jnp.vstack((0.6 * eye, 0.8 * eye, jnp.zeros((1, 2)), jnp.array([0.45, -0.23])))
    params.set_x_eta_0(initial, jnp.array([[0.2, -0.1], [0.3, 0.4], [-0.5, 0.6]]))
    direction = jax.tree.map(jnp.zeros_like, params)
    direction.a_x_0[...] = jnp.array([
        [0.2, 0.1], [0.3, -0.2], [0.4, 0.3],
        [-0.1, 0.2], [0.3, -0.5], [0.0, 0.0],
    ])
    return ode, params, direction


def perturb(params, direction, displacement):
    return jax.tree.map(lambda a, da: a + displacement * da, params, direction)


class NeuralIPCATransportTests(unittest.TestCase):
    def test_field_derivatives_at_repeated_positive_singular_values(self):
        with jax.enable_x64():
            ode, params, direction = repeated_spectrum_problem()
            state = ode.x_0(params)
            np.testing.assert_allclose(np.linalg.svd(state[:2, :], compute_uv=False), [0.6, 0.6])

            def field_at(displacement):
                return ode.vector_field(0., state, perturb(params, direction, displacement))

            value, jvp = jax.jvp(field_at, (jnp.array(0.),), (jnp.array(1.),))
            eps = 2e-6
            centered = (field_at(eps) - field_at(-eps)) / (2 * eps)
            self.assertGreater(float(jnp.linalg.norm(centered)), 0.1)
            np.testing.assert_allclose(jvp, centered, rtol=1e-7, atol=1e-9)

            actual, _, explicit = ode.dxa_vector_field(0., state, params, jnp.zeros_like(state), direction)
            np.testing.assert_allclose(actual, value, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(explicit, jvp, rtol=1e-12, atol=1e-12)

            cotangent = jnp.arange(state.size, dtype=state.dtype).reshape(state.shape) / state.size
            pullback = ode.da_vector_field_adj(0., state, params, cotangent)
            np.testing.assert_allclose(dot_pytree(pullback, direction), jnp.vdot(cotangent, jvp),
                                       rtol=1e-12, atol=1e-12)

    def test_singular_leading_block_retains_the_svd_forward_value(self):
        with jax.enable_x64():
            _, params, _ = repeated_spectrum_problem()
            initial = params.a_x_0[...].at[:2, :].set(0.).at[2:4, :].set(jnp.eye(2))
            params.set_x_eta_0(initial, params.a_eta_0[...])
            frame, eta = params._initial_frame_and_transport()
            p = frame.shape[1]
            u, s, vt = jnp.linalg.svd(frame[:p, :])
            v = jnp.zeros_like(frame).at[p:, :].set(params.a_eta_0)
            paper_eta = v - (jnp.eye(frame.shape[0], p) @ u + frame @ vt.T) @ (
                jnp.diag(1 / (1 + s)) @ vt @ (frame.T @ v))
            self.assertTrue(np.isfinite(eta).all())
            np.testing.assert_allclose(eta, paper_eta, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(frame.T @ eta, 0., atol=1e-12)

    def test_checkpointed_and_full_history_adjoints_at_repeated_spectrum(self):
        with jax.enable_x64():
            ode, params, direction = repeated_spectrum_problem()
            rng = np.random.default_rng(616)
            n_steps, h, n_inner, l2reg = 8, 0.09, 20, 0.2
            design = rng.normal(size=(n_steps, 9, 5))
            returns = rng.normal(size=(n_steps, 9))
            rr = jnp.asarray(np.einsum("ti,ti->t", returns, returns))
            zr = jnp.asarray(np.einsum("tij,ti->tj", design, returns))
            zz = jnp.asarray(np.einsum("tij,tik->tjk", design, design))
            cfg = (0., n_steps * h, n_steps, n_inner)
            ts = jnp.arange(n_steps + 1) / n_steps * cfg[1]

            def objective(alp):
                return loss_nograd(alp, ode, rr, zr, zz, l2reg, cfg)[0]

            value, jvp = jax.jvp(objective, (params,), (direction,))
            eps = 2e-6
            centered = (objective(perturb(params, direction, eps))
                        - objective(perturb(params, direction, -eps))) / (2 * eps)
            np.testing.assert_allclose(jvp, centered, rtol=1e-7, atol=1e-8)

            checkpointed = loss_fn(params, ode, rr, zr, zz, l2reg, cfg)[:2]
            full_history = _compiled_full_history_adjoint(ode, ts, n_inner, l2reg)(params, rr, zr, zz)
            for loss, grad in (checkpointed, full_history):
                self.assertTrue(all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(grad)))
                np.testing.assert_allclose(loss, value, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(dot_pytree(grad, direction), jvp, rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
