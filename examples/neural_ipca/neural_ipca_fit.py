"""Shared fitting and scoring functions for the Neural IPCA examples."""

import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla

from jmode.core.flax_parametrized_ode import NeuralManifoldParameters
from jmode.models.neural_ipca_ode import NeuralIpcaODE


@jax.jit(static_argnums=(3,))
def fast_cost(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg):
    # Row zero belongs to the first right endpoint, at t0 + h.
    i = jnp.rint((t-t0)/h).astype(int) - 1

    beta = w[:-1, :] @ w[-1, :]
    residual_loss = (RR[i] - 2 * beta @ ZR[i] + beta @ (ZZ[i] @ beta))
    penalty = l2reg * jnp.sum(ode.vector_field(t, w, alp)**2)
    return residual_loss + penalty


# @jax.jit(static_argnums=1)
def loss_fn(alp: NeuralManifoldParameters,
            ode: NeuralIpcaODE,
            RR: jnp.ndarray, ZR: jnp.ndarray, ZZ: jnp.ndarray,
            l2reg, extra_cfg, *, return_status: bool = False):
    """Return the loss, gradient and final state, with optional solver diagnostics."""
    t0 = extra_cfg[0]
    t_end = extra_cfg[1]
    n_inner = extra_cfg[-1]
    n_time = RR.shape[0]
    h = (t_end - t0) / n_time
    ts = t0 + jnp.arange(n_time + 1) / n_time * (t_end - t0)

    adjoint = ode.adjoint_gradient_with_status if return_status else ode.adjoint_gradient
    result = adjoint(
        alp,
        lambda t, w, alp: (
            fast_cost(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg),
            *jax.grad(fast_cost, argnums=(1, 2))(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg)),
        lambda t, w, alp: (0., jnp.zeros_like(w), jax.tree.map(jnp.zeros_like, alp)),
        ts, n_inner,
    )

    if return_status:
        result, status = result
        return result[4], result[-1], result[1], status
    return result[4], result[-1], result[1]


@jax.jit(static_argnums=(1, 6))
def loss_nograd(alp: NeuralManifoldParameters,
                ode: NeuralIpcaODE,
                RR: jnp.ndarray, ZR: jnp.ndarray, ZZ: jnp.ndarray,
                l2reg, extra_cfg):
    """ Objective function
    """
    t0 = extra_cfg[0]
    t_end = extra_cfg[1]

    n_inner = extra_cfg[-1]
    n_time = RR.shape[0]
    h = (t_end - t0) / n_time
    ts = t0 + jnp.arange(n_time + 1) / n_time * (t_end - t0)

    ret = ode.integrate(alp,
                        lambda t, w, alp: (
                            fast_cost(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg),
                            *jax.grad(fast_cost, argnums=(1, 2))(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg)),
                        lambda t, w, alp: (0, jnp.zeros_like(w),
                                           jax.tree.map(jnp.zeros_like, alp)),
                        ts, n_inner)

    return ret[-1], ret[0]


@jax.jit(static_argnums=1)
def loss_check(alp, ode, RR, ZR, ZZ, n_inss, l2reg, cfg):
    """ Objective function, but also check with out of sample data
    """
    n1, p = ode.man.shape
    t0, t_final, n_train, n_out, n_inner = cfg

    h = (cfg[1] - cfg[0])/(n_inss.shape[0]-1)
    y0 = ode.x_0(alp)
    y = y0[...]
    mu = ode.initialize_mu()

    t = t0
    spl_sum = jnp.zeros(2)
    cost = jnp.zeros(2)

    def step(carry, inputs):
        y0, y, mu, t, spl_sum, cost = carry
        i, rr, zr, zz = inputs
        t_next = t + h

        y, mu = ode.forward_step(
            t, t_next, y0, y, mu, alp, n_inner
        )

        beta = y[:-1, :] @ y[-1, :]
        val = rr - 2 * beta @ zr + beta @ zz @ beta
        valcost = val + l2reg * jnp.sum(
            ode.vector_field(t_next, y, alp)**2
        )

        group = (i >= n_train).astype(jnp.int32)
        spl_sum = spl_sum.at[group].add(val)
        cost = cost.at[group].add(h * valcost)

        return (y, y, mu, t_next, spl_sum, cost), None

    (y0, y, mu, t, spl_sum, cost), _ = jax.lax.scan(
        step,
        (y0, y, mu, t, spl_sum, cost),
        (jnp.arange(RR.shape[0]), RR, ZR, ZZ),
    )
    idx = jnp.arange(RR.shape[0])
    denom = jnp.array([jnp.sum(jnp.where(idx < n_train, RR, 0)),
                       jnp.sum(jnp.where(idx >= n_train, RR, 0))])

    spl_R2 = 1 - spl_sum / denom
    # in_spl_R2 = 1 - spl_sum[0]/RR[:n_train+1]
    # out_spl_R2 = 1 - spl_sum[1]/RR[n_train+1:]

    return cost, cost.sum(), spl_sum, denom, spl_R2


def initialize_factor(X, n_factors):
    # X has size n_char times T
    # X@X.T has size n_char times n_char
    # Xstack = jnp.hstack(X)
    U, s, VT = jla.svd(X.T, full_matrices=False)
    # truncate at n_factors, return F, W1 (size n_factors, n_chars
    return X@U[:, :n_factors], U[:, :n_factors].T


def fit_and_backtest_als(X, RR, ZR, ZZ, n_train, out_sample_interval, n_factors,
                         max_iter, tol):
    factors, _ = initialize_factor(X[:n_train], n_factors)

    ZZ_train = ZZ[:n_train]
    ZR_train = ZR[:n_train]
    RR_train = RR[:n_train]

    n_chars = ZZ.shape[-1]

    def step(state):
        iteration, _, factors, previous_loss, _ = state

        design = jnp.einsum(
            "tk,tl,tpq->kplq", factors, factors, ZZ_train
        ).reshape(n_factors * n_chars, n_factors * n_chars)

        target = jnp.einsum("tk,tp->kp", factors, ZR_train)

        gamma = jla.lstsq(
            design, target.ravel(), rcond=None
        )[0].reshape((n_chars, n_factors), order="F")

        gzzg = jnp.einsum("ck,tcd,dl->tkl", gamma, ZZ_train, gamma)
        gzr = jnp.einsum("ck,tc->tk", gamma, ZR_train)

        factors = jax.vmap(
            lambda A, b: jla.lstsq(A, b, rcond=None)[0]
        )(gzzg, gzr)

        beta = factors @ gamma.T
        loss = jnp.sum(
            RR_train
            - 2 * jnp.einsum("tp,tp->t", beta, ZR_train)
            + jnp.einsum("tp,tpq,tq->t", beta, ZZ_train, beta)
        )

        converged = jnp.abs(previous_loss - loss) <= tol

        u, s, vh = jla.svd(gamma, full_matrices=False)
        # U = u@vh

        U1, s1, Vh = jla.svd((vh.T*s)@vh@factors.T, full_matrices=False)
        normalized_gamma = u@vh@U1
        normalized_factors = Vh.T*s1[None, :]

        return (iteration + 1, normalized_gamma, normalized_factors,
                loss, converged)

    initial = (
        jnp.int32(0),
        jnp.zeros((n_chars, n_factors), dtype=factors.dtype),
        factors,
        jnp.asarray(jnp.inf, dtype=factors.dtype),
        jnp.bool_(False),
    )

    iterations, gamma, factors, loss, converged = jax.lax.while_loop(
        lambda state: (state[0] < max_iter) & ~state[4],
        step,
        initial,
    )

    beta_out = jnp.tile((gamma @ jnp.mean(factors, axis=0))[None, :], (out_sample_interval, 1))
    loss_out = jnp.sum(
        RR[n_train:]
        - 2 * jnp.einsum("tp,tp->t", beta_out, ZR[n_train:])
        + jnp.einsum("tp,tpq,tq->t", beta_out, ZZ[n_train:], beta_out)
    )
    idx = jnp.arange(RR.shape[0])
    denom = jnp.array([jnp.sum(jnp.where(idx < n_train, RR, 0)),
                       jnp.sum(jnp.where(idx >= n_train, RR, 0))])

    R2 = 1-jnp.array([loss, loss_out])/denom
    return gamma, factors, iterations, loss, converged, loss_out, denom, R2
