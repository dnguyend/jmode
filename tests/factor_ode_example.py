"""Compare forward and discrete adjoint sensitivities for a Factor ODE."""

import jax
import jax.numpy as jnp
import numpy as np

from jmode.core.mid_point import ImplicitMidPoint
from jmode.manifolds.factor import Factor
from jmode.models.demo_factor_ode import ParametrizedFactorODEDemo
from jmode.utils.random import RandomKey


@jax.jit
def jax_FG3(t, x, alp, amat):
    n_p = x.reshape(-1).shape[0]
    alpm = alp[:n_p].reshape(x.shape)
    return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x), axis=(0, 1)) + jnp.sum((alpm.T@x@x.T@alpm)**3), \
        jnp.einsum('ij,jl->il', amat+amat.T, x) + 6*alpm@(alpm.T@x@x.T@alpm)**2@alpm.T@x, \
        jnp.zeros_like(alp).at[:n_p].set((6*x@x.T@alpm@(alpm.T@x@x.T@alpm)**2).reshape(-1))


@jax.jit
def jax_gG3(t, x, alp, amatg):
    n_p = x.reshape(-1).shape[0]
    alpm1 = alp[1:n_p+1].reshape(x.shape)

    return jnp.sum(x*jnp.einsum('ij,jl->il', amatg, x), axis=(0, 1)) \
        + t*jnp.sum((alpm1.T@x@x.T@alpm1)**3), \
        jnp.einsum('ij,jl->il', amatg+amatg.T, x) + 6*t*alpm1@(alpm1.T@x@x.T@alpm1)**2@alpm1.T@x, \
        jnp.zeros_like(alp).at[1:n_p+1].set((t*(6*x@x.T@alpm1@(alpm1.T@x@x.T@alpm1)**2)).reshape(-1))


def _compare_sim(n, p):
    with jax.enable_x64():
        key = RandomKey(0)
        n1 = n + 1
        manifold = Factor((n1, p), jnp.array([1.0, 0.5, 1.0]))
        ode = ParametrizedFactorODEDemo(manifold, ImplicitMidPoint, [0.1, 0.2])

        drift_size = 2 * n1 * p - 1
        drift = 0.1 * key.randn((2 * drift_size,))
        displacement = 0.05 * key.randn((n1 * p,))
        alp = jnp.concatenate((drift, displacement))
        direction = key.randn(alp.shape)
        ts = jnp.linspace(0.0, 0.5, 51)
        n_inner = 12

        amat = key.randn((n1, n1))
        amatg = key.randn((n1, n1))

        def terminal_payoff(t, state, params):
            return jax_FG3(t, state, params, amat)

        def path_payoff(t, state, params):
            return jax_gG3(t, state, params, amatg)

        for label, path in (("Terminal payoff", None), ("Terminal and path payoffs", path_payoff)):
            def objective(params):
                return ode.integrate(params, path, terminal_payoff, ts, n_inner)[-1]

            value, tangent = jax.jvp(objective, (alp,), (direction,))
            result = ode.adjoint_gradient(alp, path, terminal_payoff, ts, n_inner)
            adjoint = jnp.vdot(result[-1], direction)
            np.testing.assert_allclose(result[4], value, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(adjoint, tangent, rtol=1e-9, atol=1e-9)
            print(f"{label} | JVP {float(tangent):.10g} | adjoint difference {float(adjoint - tangent):.3g}")


def compareSim():
    _compare_sim(5, 3)


def compareSimBig():
    _compare_sim(1000, 20)


if __name__ == "__main__":
    compareSim()
