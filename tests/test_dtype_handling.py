"""Dtype regressions for the linkage solve and Neural IPCA adjoints."""

import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from examples.neural_ipca.generate_neural_ipca_data import _compiled_full_history_adjoint
from examples.neural_ipca.neural_ipca_fit import fast_cost
from jmode.core.euler import Euler
from jmode.manifolds.factor import Factor
from jmode.manifolds.linkage import CircularLinkage
from jmode.models.neural_ipca_ode import NeuralIpcaODE, aMLP, aMLPManifoldParameters
from jmode.utils.flax_utils import dot_pytree
from jmode.utils.utils import cyclic_solve


class DtypeHandlingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(jax.enable_x64())

    def test_explicit_float32_linkage_in_an_x64_process(self):
        position = jnp.array([[0., 1., .4], [0., 0., 1.], [0., 0., .2]], dtype=jnp.float32)
        mass = jnp.array([.6, 1.3, 2.1], dtype=jnp.float32)
        manifold = CircularLinkage(position, mass)
        rhs = jnp.ones(3, dtype=jnp.float32)

        normal = manifold.n_func(position, rhs)
        self.assertEqual(normal.dtype, jnp.float32)
        np.testing.assert_allclose(manifold.d_constraint(position, normal), rhs, rtol=0, atol=5e-7)
        tangent = manifold.aff_proj(position, normal)
        self.assertEqual(tangent.dtype, jnp.float32)
        np.testing.assert_allclose(manifold.d_constraint(position, tangent), 0., rtol=0, atol=5e-7)

        retracted = manifold.approx_nearest(1.05 * position)
        self.assertEqual(retracted.dtype, jnp.float32)
        np.testing.assert_allclose(manifold.constraint(retracted), 0., rtol=0, atol=5e-7)

    def test_cyclic_solver_accepts_different_matrix_and_rhs_dtypes(self):
        diag_off = jnp.array([[4., .5], [3., .25], [2., .125]], dtype=jnp.float32)
        rhs = jnp.array([1., 2., -1.], dtype=jnp.float64)
        dense = np.array([[4., .5, .125], [.5, 3., .25], [.125, .25, 2.]])
        result = cyclic_solve(diag_off, rhs)
        self.assertEqual(result.dtype, jnp.float64)
        np.testing.assert_allclose(result, np.linalg.solve(dense, rhs), rtol=1e-14)

    def test_ipca_adjoint_storage_modes_with_float32_network_leaves(self):
        rng = np.random.default_rng(8891)
        n, p = 5, 2
        manifold = Factor((n + 1, p), jnp.array([1.2, .6, 1.3]))
        ode = NeuralIpcaODE(manifold, Euler, ())
        params = aMLPManifoldParameters(aMLP(manifold, rngs=nnx.Rngs(1)), manifold)
        frame = np.linalg.qr(rng.normal(size=(n, p)))[0]
        x0 = jnp.asarray(np.vstack([frame, [.2, -.7]]))
        params.set_x_eta_0(x0, jnp.asarray(.2 * rng.normal(size=(n - p, p))))
        ts = jnp.linspace(0., .4, 5)
        n_inner, l2reg = 20, .2
        rr = jnp.ones(4)
        zr = jnp.asarray(rng.normal(size=(4, n)))
        zz = jnp.broadcast_to(jnp.eye(n), (4, n, n))
        self.assertEqual(params.model.linear1.kernel.dtype, jnp.float32)
        self.assertEqual(x0.dtype, jnp.float64)
        self.assertEqual(ts.dtype, jnp.float64)

        def cost(t, state, alp):
            return fast_cost(t, state, alp, ode, rr, zr, zz, 0., .1, l2reg)

        payoff = jax.value_and_grad(cost, argnums=(1, 2))

        def path(t, state, alp):
            value, (dx, da) = payoff(t, state, alp)
            return value, dx, da

        def terminal(t, state, alp):
            return 0., jnp.zeros_like(state), jax.tree.map(jnp.zeros_like, alp)

        def objective(alp):
            return ode.integrate(alp, path, terminal, ts, n_inner)[-1]

        direction = jax.tree.map(jnp.ones_like, params)
        value, jvp = jax.jvp(objective, (params,), (direction,))
        checkpointed = ode.adjoint_gradient(params, path, terminal, ts, n_inner)
        stored = ode.adjoint_gradient(params, path, terminal, ts, n_inner, store_trajectory=True)
        compiled = _compiled_full_history_adjoint(ode, ts, n_inner, l2reg)(params, rr, zr, zz)

        for loss, gradient in ((checkpointed[4], checkpointed[-1]), (stored[4], stored[-1]), compiled):
            np.testing.assert_allclose(loss, value, rtol=1e-12)
            np.testing.assert_allclose(dot_pytree(gradient, direction), jvp, rtol=5e-7, atol=1e-8)
            for leaf, expected in zip(jax.tree.leaves(gradient), jax.tree.leaves(checkpointed[-1]), strict=True):
                self.assertEqual(leaf.dtype, expected.dtype)
                np.testing.assert_allclose(leaf, expected, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
