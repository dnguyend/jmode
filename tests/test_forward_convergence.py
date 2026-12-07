"""Run with PYTHONPATH=. python -m unittest discover -s tests -p test_forward_convergence.py."""

import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from jmode.core.flax_parametrized_ode import NeuralParametrizedODE
from jmode.core.mid_point import ImplicitMidPoint
from jmode.core.parametrized_ode import ForwardTolerances, ParametrizedODE, StepConvergenceError
from jmode.manifolds.global_manifold import GlobalManifold


class Line(GlobalManifold):
    def __init__(self):
        self.coshape = (1,)

    def constraint(self, state):
        return state[1:]

    def n_func(self, state, multiplier):
        return jnp.concatenate((jnp.zeros_like(multiplier), multiplier))


class LinearLineODE(ParametrizedODE):
    def x_0(self, alp):
        return jnp.stack((alp, jnp.zeros_like(alp)))

    def vector_field(self, t, state, alp):
        return self.static_pars[0] * state


class NeuralParameters(nnx.Module):
    def __init__(self, initial):
        self.initial = nnx.Param(initial)


class NeuralLineODE(NeuralParametrizedODE):
    def x_0(self, alp):
        x = alp.initial[...]
        return jnp.stack((x, jnp.zeros_like(x)))

    def vector_field(self, t, state, alp):
        return self.static_pars[1] * state


def terminal(t, state, alp):
    return state[0], jnp.array([1, 0], dtype=state.dtype), jax.tree.map(jnp.zeros_like, alp)


class ForwardConvergenceTests(unittest.TestCase):
    def test_step_residual_failure_blocks_stored_and_checkpointed_adjoint(self):
        ode = LinearLineODE(Line(), ImplicitMidPoint, [-4.0])
        ts = jnp.array([0., 1., 1.125])
        alp = jnp.array(1.)
        y0 = ode.x_0(alp)
        reverse_calls = []

        def recording_terminal(t, state, params):
            jax.debug.callback(lambda _: reverse_calls.append(True), t)
            return terminal(t, state, params)

        with self.assertRaises(StepConvergenceError):
            ode.forward_step(ts[0], ts[1], y0, y0, ode.initialize_mu(), alp, 10)
        with self.assertRaises(StepConvergenceError) as caught:
            ode.integrate(alp, None, recording_terminal, ts, 10)
        status = caught.exception.status
        self.assertEqual(int(status.step), 1)
        self.assertEqual(float(status.t0), 0.)
        self.assertEqual(float(status.t1), 1.)
        self.assertEqual(int(status.iterations), 10)
        self.assertEqual(float(status.step_residual), 4096.)
        self.assertEqual(float(status.constraint_residual), 0.)
        self.assertTrue(bool(status.finite))

        for stored in (False, True):
            with self.subTest(stored=stored):
                with self.assertRaises(StepConvergenceError):
                    ode.adjoint_gradient(alp, None, recording_terminal, ts, 10, store_trajectory=stored)
                compiled = jax.jit(lambda a: ode.adjoint_gradient_with_status(
                    a, None, recording_terminal, ts, 10, store_trajectory=stored))
                result, status = compiled(alp)
                self.assertTrue(np.isnan(result[-1]))
                with self.assertRaises(StepConvergenceError):
                    status.raise_if_failed()
        jax.effects_barrier()
        self.assertEqual(reverse_calls, [])

    def test_reports_first_failed_interval_after_an_accepted_step(self):
        ode = LinearLineODE(Line(), ImplicitMidPoint, [-4.0])
        ts = jnp.array([0., .125, 1.125, 1.25])
        alp = jnp.array(1.)
        for stored in (False, True):
            _, status = ode.adjoint_gradient_with_status(
                alp, None, terminal, ts, 24, store_trajectory=stored)
            self.assertEqual(int(status.step), 2)
            self.assertEqual(float(status.t0), .125)
            self.assertEqual(float(status.t1), 1.125)

    def test_neural_update_heuristic_does_not_accept_an_inaccurate_step(self):
        ode = NeuralLineODE(Line(), ImplicitMidPoint, [None, -1.])
        ode.forward_update_tol = 2.
        alp = NeuralParameters(jnp.array(1.))
        _, status = ode.integrate_with_status(alp, None, terminal, jnp.array([0., 1.]), 64)
        self.assertEqual(int(status.iterations), 1)
        self.assertEqual(float(status.step_residual), .5)
        self.assertFalse(bool(status.ok))

    def test_converged_step_and_sensitivity(self):
        for ode_class in (LinearLineODE, NeuralLineODE):
            for dtype in (jnp.float32, jnp.float64):
                with self.subTest(ode_class=ode_class.__name__, dtype=dtype), jax.enable_x64(dtype == jnp.float64):
                    alp = jnp.array(1., dtype=dtype)
                    if ode_class is NeuralLineODE:
                        ode = ode_class(Line(), ImplicitMidPoint, [None, -1.])
                        params = NeuralParameters(alp)
                    else:
                        ode = ode_class(Line(), ImplicitMidPoint, [-1.])
                        params = alp
                    ts = jnp.array([0., 1.], dtype=dtype)

                    @jax.jit
                    def objective(a):
                        result, status = ode.integrate_with_status(a, None, terminal, ts, 64)
                        return result[-1], status

                    value, status = objective(params)
                    status.raise_if_failed()
                    self.assertLessEqual(float(status.step_residual), float(status.step_tol))
                    np.testing.assert_allclose(value, 1 / 3, atol=3e-7)
                    tangent = jax.tree.map(jnp.ones_like, params)
                    _, derivative = jax.jvp(lambda a: objective(a)[0], (params,), (tangent,))
                    for stored in (False, True):
                        gradient = ode.adjoint_gradient(params, None, terminal, ts, 64,
                                                        store_trajectory=stored)[-1]
                        leaf, = jax.tree.leaves(gradient)
                        np.testing.assert_allclose(leaf, derivative, atol=3e-7)

    def test_independent_constraint_and_nonfinite_checks(self):
        ode = LinearLineODE(Line(), ImplicitMidPoint, [0.])
        alp = jnp.array(1.)
        y0 = ode.x_0(alp)
        y = jnp.array([1., 1.])
        mu = jnp.array([1.])

        @jax.jit
        def check(guess, tolerances):
            return ode.forward_step_with_status(0., 1., y0, guess, mu, alp, 0,
                                                forward_tolerances=tolerances)[1]

        status = check(y, ForwardTolerances(0., 0.5))
        self.assertEqual(float(status.step_residual), 0.)
        self.assertEqual(float(status.constraint_residual), 1.)
        self.assertFalse(bool(status.ok))
        check(y, ForwardTolerances(0., 1.)).raise_if_failed()
        self.assertFalse(bool(check(y.at[0].set(jnp.inf), ForwardTolerances(0., 1.)).finite))


if __name__ == "__main__":
    unittest.main()
