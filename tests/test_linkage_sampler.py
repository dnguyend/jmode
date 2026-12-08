"""Regression checks for the feasibility of sampled linkage states."""

import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from jmode.manifolds.linkage import CircularLinkage, TangentCircularLinkage
from jmode.utils.random import RandomKey


def linkage_data(dtype):
    position = jnp.array([[0., 1., 1.15, -.2],
                          [0., .1, 1.1, .75],
                          [0., .32, -.2, .4]], dtype=dtype)
    mass = jnp.array([.6, 1.6, .8, 2.3], dtype=dtype)
    return position, mass


class LinkageSamplerTests(unittest.TestCase):
    def test_rejects_edges_that_are_too_short(self):
        position, mass = linkage_data(jnp.float32)
        manifold = CircularLinkage(position, mass)
        with patch.object(manifold, "approx_nearest",
                          side_effect=(.5 * position, position)) as project:
            sample = manifold.rand_point(RandomKey(2), max_attempts=2)

        self.assertEqual(project.call_count, 2)
        np.testing.assert_array_equal(sample, position)

    def test_failure_reports_attempt_count_and_best_residual(self):
        position, mass = linkage_data(jnp.float32)
        manifold = CircularLinkage(position, mass)
        with patch.object(manifold, "approx_nearest", return_value=.5 * position) as project:
            with self.assertRaisesRegex(RuntimeError, r"3 attempts.*residual was .*tolerance 1e-09"):
                manifold.rand_point(RandomKey(2), max_attempts=3)
        self.assertEqual(project.call_count, 3)

    def test_tangent_sampler_checks_the_velocity_constraint(self):
        position, mass = linkage_data(jnp.float32)
        manifold = TangentCircularLinkage(position, mass)
        with patch.object(manifold.base, "approx_nearest", return_value=position):
            with patch.object(manifold.base, "rand_vec",
                              side_effect=(position, jnp.zeros_like(position))) as project_velocity:
                sample = manifold.rand_point(RandomKey(2), tol=1e-5, max_attempts=2)
        self.assertEqual(project_velocity.call_count, 2)
        np.testing.assert_array_equal(sample[3:], 0.)

    def test_seeded_samples_meet_the_requested_tolerance(self):
        for dtype, tol in ((jnp.float32, 1e-5), (jnp.float64, 1e-9)):
            with self.subTest(dtype=dtype), jax.enable_x64(dtype == jnp.float64):
                position, mass = linkage_data(dtype)
                for manifold_type in (CircularLinkage, TangentCircularLinkage):
                    manifold = manifold_type(position, mass)
                    sample = manifold.rand_point(RandomKey(2), tol=tol)
                    self.assertTrue(np.isfinite(sample).all())
                    self.assertLessEqual(float(jnp.max(jnp.abs(manifold.constraint(sample)))), tol)


if __name__ == "__main__":
    unittest.main()
