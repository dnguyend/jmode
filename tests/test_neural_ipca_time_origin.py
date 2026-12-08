"""Regression checks for the time origin and right-endpoint monthly scoring."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from examples.neural_ipca.neural_ipca_fit import loss_check, loss_fn, loss_nograd
from jmode.core.euler import Euler
from jmode.core.parametrized_ode import ParametrizedODE
from jmode.manifolds.factor import Factor


class LinearFactorODE(ParametrizedODE):
    def x_0(self, slope):
        return jnp.stack((jnp.ones_like(slope), jnp.zeros_like(slope)))[:, None]

    def vector_field(self, t, state, slope):
        return jnp.stack((jnp.zeros_like(slope), slope))[:, None]


class TimeDependentFactorODE(LinearFactorODE):
    def vector_field(self, t, state, slope):
        return t * super().vector_field(t, state, slope)


class NeuralIPCATimeOriginTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(jax.enable_x64())
        self.manifold = Factor((2, 1), jnp.ones(3))
        self.counts = jnp.arange(5)
        self.h = .25
        self.n_inner = 8

    def check_objectives(self, ode, slope, t0, returns, l2reg, expected, expected_grad):
        panel = returns**2, returns[:, None], jnp.ones((4, 1, 1))
        cfg = (t0, t0 + 1., 4, self.n_inner)
        check_cfg = (t0, t0 + 1., 2, 2, self.n_inner)

        def objective(a):
            return loss_nograd(a, ode, *panel, l2reg, cfg)[0]

        forward, jvp = jax.jvp(objective, (slope,), (jnp.ones_like(slope),))
        adjoint, gradient, _ = loss_fn(slope, ode, *panel, l2reg, cfg)
        _, scored, _, _, _ = loss_check(slope, ode, *panel, self.counts, l2reg, check_cfg)
        np.testing.assert_allclose([forward, adjoint, scored], expected, rtol=0, atol=1e-14)
        np.testing.assert_allclose([jvp, gradient], expected_grad, rtol=0, atol=1e-14)

    def test_same_months_are_scored_at_shifted_time_origins(self):
        ode = LinearFactorODE(self.manifold, Euler, [])
        returns = self.h * jnp.arange(1, 5)
        scale = self.h * jnp.sum(returns**2)
        for t0 in (-.375, 0., .25):
            for slope in (1., 1.25):
                with self.subTest(t0=t0, slope=slope):
                    self.check_objectives(
                        ode, jnp.array(slope), t0, returns, 0.,
                        scale * (slope - 1.)**2, 2 * scale * (slope - 1.))

    def test_time_dependent_penalty_uses_each_right_endpoint(self):
        ode = TimeDependentFactorODE(self.manifold, Euler, [])
        t0, l2reg = .25, .125
        left_times = t0 + self.h * jnp.arange(4)
        right_times = left_times + self.h
        # Left-endpoint Euler updates give these exact monthly returns at slope 1.
        returns = self.h * jnp.cumsum(left_times)
        penalty = self.h * l2reg * jnp.sum(right_times**2)
        self.check_objectives(ode, jnp.array(1.), t0, returns, l2reg, penalty, 2 * penalty)


if __name__ == "__main__":
    unittest.main()
