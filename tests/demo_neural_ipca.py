import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import random, jvp, grad, jit
from jax.numpy import zeros
from flax import nnx
import optax
from IPython.display import clear_output
import matplotlib.pyplot as plt

from jmode.models.mid_point_flax import MidPoint
from jmode.models.euler import Euler

from jmode.utils.flax_utils import (
    flax_zeros_like, flax_update, flax_add, flax_random_like,
    dot_pytree, print_pytree)

from jmode.utils.random import RandomKey
from jmode.utils.utils import sym

from jmode.manifolds.factor import Factor
from jmode.models.flax_parametrized_ode import (
    NeuralManifoldParameters,
    NeuralParametrizedODE)
from jmode.models.neural_ipca_ode import (
    aMLPManifoldParameters,
    aMLP,
    NeuralIpcaODE)

from jmode.utils.utils import (grand, make_complement_basis,
                               asym)

jax.config.update("jax_enable_x64", True)


data_file = "/home/dnguyen/dev/ipca-code/reports/ipca_panels.npz"
save_tag = "/home/dnguyen/dev/ipca-code/reports/ipca_panels"


def cz(a):
    return jnp.max(jnp.abs(a))


@jax.jit(static_argnums=(3,))
def fast_cost(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg):
    i = jnp.rint((t-t0)/h).astype(int) - 1

    beta = w[:-1, :] @ w[-1, :]
    residual_loss = (RR[i] - 2 * beta @ ZR[i] + beta @ (ZZ[i] @ beta))
    penalty = l2reg * jnp.sum(ode.vector_field(t, w, alp)**2)
    return residual_loss + penalty


# @jax.jit(static_argnums=1)
def loss_fn(alp: NeuralManifoldParameters,
            ode: NeuralIpcaODE,
            RR: jnp.ndarray, ZR: jnp.ndarray, ZZ: jnp.ndarray,
            l2reg, extra_cfg):
    """ Objective function
    """
    t0 = extra_cfg[0]
    t_end = extra_cfg[1]
    n_inner = extra_cfg[-1]    
    h = (t_end - t0)/RR.shape[0]
    n_time = RR.shape[0]
    ts = jnp.arange(n_time+1)/n_time*(t_end-t0)

    ret = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   fast_cost(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg),
                                   *jax.grad(fast_cost, argnums=(1, 2))(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg)),
                               lambda t, w, alp: (
                                   0., jnp.zeros_like(w),
                                   jax.tree.map(jnp.zeros_like, alp)),
                               ts, n_inner)

    return ret[4], ret[-1], ret[1]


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
    h = (t_end - t0)/n_time
    ts = jnp.arange(n_time+1)/n_time*(t_end-t0)
    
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

        y, mu = ode.forward_step(
            t, t + h, y0, y, mu, alp, n_inner
        )

        beta = y[:-1, :] @ y[-1, :]
        val = rr - 2 * beta @ zr + beta @ zz @ beta
        valcost = val + l2reg * jnp.sum(
            ode.vector_field(t, y, alp)**2
        )

        group = (i >= n_train).astype(jnp.int32)
        spl_sum = spl_sum.at[group].add(val)
        cost = cost.at[group].add(h * valcost)

        return (y, y, mu, t + h, spl_sum, cost), None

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


def loss_check_slow(alp: NeuralManifoldParameters,
                    ode: NeuralIpcaODE,
                    R: jnp.ndarray, Z: jnp.ndarray, cfg):
    """ Objective function
    """
    dlt = 1e-2
    t0, t_final, n_train, n_out, n_inner = cfg

    def gr_proj(x, omg):
        return omg - x@(x.T@omg)

    def translate_eta(x0, x1, alp):
        n1, p = ode.man.shape
        Inp = jnp.zeros((n1-1, p)).at[:p, :].set(jnp.eye(p))
        vInp = jnp.zeros((n1-1, p)).at[p:, :].set(alp.a_eta_0[...])
        eta_0 = Factor.grass_transport(Inp, x0, vInp)
        eta_1 = gr_proj(x1, eta_0@(x0.T@x1) - x0@(eta_0.T@x1))
        return Factor.grass_transport(x1, Inp, eta_1)[p:, :]
    
    def fcost_t(t, w, alp, Y, C, t0):
        # i = jnp.minimum((t-t0)//h, Y.shape[1]-1).astype(int)
        i = jnp.rint(jnp.minimum((t-t0)/h, Y.shape[1]-1)).astype(int)

        return jnp.sum((Y[:, i] - C[:, :, i]@w[:-1, :]@w[-1, :])**2) \
            + dlt*jnp.sum(ode.vector_field(t, w, alp)**2)
    
    h = (cfg[1] - cfg[0])/Y.shape[1]
    ret = ode.integrate(alp,
                        lambda t, w, alp: (
                            fcost_t(t, w, alp, Y[:, :n_train], C[:, :, :n_train], t0),
                            jax.grad(lambda w: fcost_t(t, w, alp, Y[:, :n_train], C[:, :, :n_train], t0))(w), 
                            jax.grad(lambda alp: fcost_t(t, w, alp, Y[:, :n_train], C[:, :, :n_train], t0))(alp)),
                        lambda t, w, alp: (
                            0.,
                            jnp.zeros_like(w),
                            jax.tree.map(jnp.zeros_like, alp)),
                        (t0, t0+n_train*h, n_train, n_inner))
    y_train = ret[0]
    ret_all = ode.integrate(alp,
                            lambda t, w, alp: (
                                fcost_t(t, w, alp, Y, C, t0),
                                jax.grad(lambda w: fcost_t(t, w, alp, Y, C, t0))(w), 
                                jax.grad(lambda alp: fcost_t(t, w, alp, Y, C, t0))(alp)),
                            lambda t, w, alp: (
                                0.,
                                jnp.zeros_like(w),
                                jax.tree.map(jnp.zeros_like, alp)),
                            (t0, t0+(n_train+n_out)*h, n_train+n_out, n_inner))
    
    ode_out = NeuralIpcaODE(ode.man, MidPoint, (y_train,))
    alp_out = nnx.clone(alp)
    # alp_out.a_x_0.value = jnp.zeros_like(alp_out.a_x_0[...])
    alp_out.a_x_0.value = y_train[...]
    alp_out.a_eta_0.value = translate_eta(ode.x_0(alp)[:-1, :], y_train[:-1, :], alp)
    
    ret_out = ode_out.integrate(alp_out,
                                lambda t, w, alp: (
                                    fcost_t(t, w, alp, Y[:, n_train:], C[:, :, n_train:], t0+n_train*h),
                                    jax.grad(lambda w: fcost_t(t, w, alp, Y[:, n_train:], C[:, :, n_train:], t0+n_train*h))(w),
                                    jax.grad(lambda alp: fcost_t(t, w, alp, Y[:, n_train:], C[:, :, n_train:], t0+n_train*h))(alp)),
                                lambda t, w, alp: (
                                    0.,
                                    jnp.zeros_like(w),
                                    jax.tree.map(jnp.zeros_like, alp)),
                                (t0+n_train*h, t0+(n_train+n_out)*h, n_out, n_inner))
    return ret, ret_all, ret_out


@nnx.jit  # Use nnx.jit instead of jax.jit to natively support NNX modules
def safe_update(model, loss):
    is_nan = jnp.isnan(loss)
    dlt = 1e-7
    
    def true_fn(m):
        for path, param in nnx.iter_graph(m):
            if isinstance(param, nnx.Param):
                param.value = dlt*jnp.ones(param.shape)
        return m

    def false_fn(m):
        return m

    model = nnx.cond(is_nan, true_fn, false_fn, model)
    return model


def test_general():
    rngs = nnx.Rngs(42)
    key = RandomKey(0)

    # rnorm = nnx.RngStream(rngs)
    # rngs.params.normal

    n = 5
    p = 3
    metric_pars = jnp.array([1., .5, 1])

    mnf = Factor((n+1, p), metric_pars)
    x = mnf.rand_point(key)
    B = key.randn((n+1-p, p))

    def gen_vec(self, x, B):
        alp0, alp1, alp2 = self.metric_pars
        x1p = make_complement_basis(x[:-1, :])
        return jnp.concatenate(
            [alp2/alp1*x[:-1, :]@asym(B[-1:, :].T@x[-1:, :]) + x1p@B[:-1, :],
             B[-1:, :]], axis=0)

    vv = gen_vec(mnf, x, B)
    print(mnf.hproj(x, vv) - vv)

    print(cz(mnf.tangent_map(x, B) - vv))

    model = aMLP(mnf, rngs=rngs, dtype=jnp.float64)
    alp = aMLPManifoldParameters(model, mnf)

    z_batch = jnp.ones((1, n+1))
    y_batch = jnp.ones((1, p))

    w0 = mnf.rand_point(key)
    print(model(w0))
    omg = mnf.rand_ambient(key)
    omg1 = mnf.rand_ambient(key)
    omg2 = mnf.rand_ambient(key)

    # grad is nan if dont randomize. Why ? b/c eigenvalues are not distinct
    alp.randomize_x_eta(rngs, w0)
    
    print(jnp.sum(omg1*mnf.d_approx_nearest_T(omg, omg2)))
    print(jnp.sum(mnf.d_approx_nearest(omg, omg1)[1]*omg2))

    t0 = 0.
    t_final = .5
    n_div = 20
    n_inner = 10
    extra_cfg = (t0, t_final, n_div, n_inner)

    ode = NeuralIpcaODE(mnf, MidPoint, ())
    

    # 4. Bind a single optimizer to the joint container

    # first - initial point
    gr1 = jax.grad(lambda alp: jnp.sum(ode.vector_field(0., w0, alp)**2))(alp)
    gr2 = ode.da_vector_field_adj(0., w0, alp, 2*ode.vector_field(0., w0, alp))
    # print(gr1.model.linear2.kernel)

    print_pytree(gr1)
    print_pytree(gr2)

    
    dlt = 1e-4
    # dalp = aMLPManifoldParameters(model, mnf)
    dalp = flax_random_like(alp, rngs.params.normal)

    ts = t0 + (t_final - t0)/n_div*jnp.arange(n_div+1)

    i_ret = ode.integrate(alp,
                          lambda t, w, alp: (
                              jnp.sum(ode.vector_field(t, w, alp)**2),
                              2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                              ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                          lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                             -2*z_batch.T@(y_batch - z_batch@w),
                                             jax.tree.map(jnp.zeros_like, alp)),
                          ts, n_inner)

    alp1 = flax_add(alp, dalp, 1, dlt)
    # nnx.update(alp1, jax.tree.map(lambda a, b: a+dlt*b, nnx.state(alp),
    #                              nnx.state(dalp)))

    print(ode.man.d_approx_nearest(alp.ambient_x_0(), jax.jvp(lambda alp: alp.ambient_x_0(), (alp,), (dalp,))[1])[1])
    print((ode.x_0(alp1) - ode.x_0(alp))/dlt)
    print(ode.da_x_0(alp, dalp)[1])

    i_ret1 = ode.integrate(alp1,
                           lambda t, w, alp: (
                               jnp.sum(ode.vector_field(t, w, alp)**2),
                               2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                               ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                           lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                              -2*z_batch.T@(y_batch - z_batch@w),
                                              jax.tree.map(jnp.zeros_like, alp)),
                           ts, n_inner)

    print((i_ret1[-1] - i_ret[-1])/dlt)

    print(jax.jvp(lambda alp: ode.integrate(alp,
                                              lambda t, w, alp: (
                                                  jnp.sum(ode.vector_field(t, w, alp)**2),
                                                  2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                                  ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                                              lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                                 -2*z_batch.T@(y_batch - z_batch@w),
                                                                 jax.tree.map(jnp.zeros_like, alp)),
                                              ts, n_inner)[-1], (alp,), (dalp,)
                  )[1])
    

    
    ret = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   jnp.sum(ode.vector_field(t, w, alp)**2),
                                   2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                   ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                               lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                  -2*z_batch.T@(y_batch - z_batch@w),
                                                  jax.tree.map(jnp.zeros_like, alp)),
                               ts, n_inner)

    print(dot_pytree(ret[-1], dalp))
    
    h = (t_final - t0)/n_div

    print(jax.jvp(lambda alp: ode.integrate(alp,
                                            lambda t, w, alp: (
                                                jnp.sum(ode.vector_field(t, w, alp)**2),
                                                2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                                ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                                            lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                               -2*z_batch.T@(y_batch - z_batch@w),
                                                               jax.tree.map(jnp.zeros_like, alp)),
                                            ts[:2], n_inner), (alp,), (dalp,)
                  )[1])

    ret1 = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   jnp.sum(ode.vector_field(t, w, alp)**2),
                                   2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                   ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                               lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                  -2*z_batch.T@(y_batch - z_batch@w),
                                                  jax.tree.map(jnp.zeros_like, alp)),
                               ts[:2], n_inner)

    print(dot_pytree(ret1[-1], dalp))


def gen_R_data(self, t0, h, Z, n_inss, alp, rnorm, sigma, n_inner):
    """ C is characterisitic
    C is given at points t0 to t_{n-1}
    Gamma is computed at points t0 to t_{n-1}
    noise and Y are at points t1 to t_n
    """
    ts = t0 + h*jnp.arange(n_inss.shape[0])

    mu = self.initialize_mu()
    W0 = self.x_0(alp)
    W = W0.copy()

    R = []

    n_time = n_inss.shape[0]-1
    for i in range(n_time):
        drift = Z[n_inss[i]:n_inss[i+1]]@W[:-1, :]@W[-1, :]
        R.append(drift + sigma*jnp.abs(drift)*rnorm(shape=(n_inss[i+1]-n_inss[i],)))
        W, mu = self.forward_step(ts[i], ts[i+1], W0, W, mu, alp, n_inner)
        W0 = W[...]

    return jnp.concatenate(R)


@jit(static_argnames=("max_ins",))
def make_sufficient_stats(R, Z, n_inss, max_ins):
    offsets = jnp.arange(max_ins)
    R = R.ravel()

    def one_month(start, stop):
        indices = start + offsets
        valid = indices < stop

        z = jnp.where(
            valid[:, None],
            jnp.take(Z, indices, axis=0, mode="clip"),
            0,
        )
        r = jnp.where(
            valid,
            jnp.take(R, indices, mode="clip"),
            0,
        )

        ZZ = z.T @ z
        ZR = z.T @ r
        RR = r @ r
        X = jnp.linalg.pinv(ZZ) @ ZR

        return RR, ZR, ZZ, X

    # return jax.vmap(one_month)(n_inss[:-1], n_inss[1:])
    return jax.lax.map(
        lambda bounds: one_month(*bounds),
        (n_inss[:-1], n_inss[1:]),
        batch_size=4,
    )
    
def load_data():
    import numpy as np
    
    with np.load(data_file, allow_pickle=False) as data:
        Z = jnp.asarray(data["Z"])
        R = jnp.asarray(data["R"])
        n_inss = data["n_inss"]          # Keep boundaries on CPU for slicing
        month_years = data["month_years"]  # String labels stay in NumPy

    max_ins = int(jnp.diff(np.asarray(n_inss)).max())
    RR, ZR, ZZ, X = make_sufficient_stats(R, Z, n_inss, max_ins)
    
    np.save(f"{save_tag}_RR.npy", RR)
    np.save(f"{save_tag}_ZR.npy", ZR)
    np.save(f"{save_tag}_ZZ.npy", ZZ)
    np.save(f"{save_tag}_n_inss.npy", n_inss)
    np.save(f"{save_tag}_month_years.npy", month_years)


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


def fast_fit_one_period(ode, alp, RR, ZR, ZZ, n_inss, n_factors, n_chars,
                        out_sample_interval,
                        n_iters, n_inner, scale, l2reg, lr,
                        eval_every, tag, interative=False):

    # xf_init = mnf.rand_point(key)
    # alp = jnp.concatenate([xf_init.ravel(), mnf.rand_hvec(key, xf_init).ravel()])
    n_tot = n_inss.shape[0] - 1
    n_train = n_tot - out_sample_interval

    # ode = NeuralIpcaODE(mnf, MidPoint, ())
    optimizer = nnx.Optimizer(alp, optax.adam(learning_rate=lr),
                              wrt=nnx.Param)

    t0 = 0.
    h = scale/12.
    t_final = (n_tot+1)*scale/12.

    print("Doing init")
    cost_init, cost_all_init, spl_sum_init, denom_init, spl_R2_init \
        = loss_check(
            alp, ode, RR, ZR, ZZ,
            n_inss, l2reg,
            (t0, t_final, n_train, out_sample_interval, n_inner))

    training_loss_init = cost_init[0]
    out_sample_init = cost_init[1]

    print(f"Initial")
    print(f"initial scaled training loss={training_loss_init/n_train*out_sample_interval} initial out sample={out_sample_init} in_R2={spl_R2_init[0]} out_R2={spl_R2_init[1]} spl_sum={spl_sum_init}")

    # eval_every = 2
    # train_steps = 4
    train_cfg = (t0, t0+h*n_train, n_train, n_inner)
    check_cfg = (t0, t_final, n_train, out_sample_interval, n_inner)

    metrics = nnx.MultiMetric(
      gradient=nnx.metrics.Average('gradient'),
      loss=nnx.metrics.Average('loss'),
    )

    metrics_history = {
      'train_loss': [],
      'out_loss': [],
      'train_gradient': [],
      'in_R2': [],
      'out_R2': []
    }
    
    for i in range(n_iters):
        """
        loss, norm_grads, _ = train_step(
            alp, optimizer, ode, metrics,
            RR[:n_train], ZR[:n_train], ZZ[:n_train],
            l2reg, train_cfg)
        """
        loss, grads, _ = loss_fn(alp, ode,
                                 RR[:n_train], ZR[:n_train], ZZ[:n_train],
                                 l2reg, train_cfg)
        
        # print(loss)
        if (i == 0) or ((i+1) % eval_every == 0):
            rret = loss_check(
                alp, ode, RR, ZR, ZZ,
                n_inss, l2reg, check_cfg)
            cost, cost_all, spl_sum, denom, spl_R2 = rret
            
            for metric, value in metrics.compute().items():  # Compute the metrics.
                metrics_history[f'train_{metric}'].append(value)  # Record the metrics.
            metrics_history['out_loss'].append(cost[1]*n_train/out_sample_interval)
            metrics_history['in_R2'].append(spl_R2[0])
            metrics_history['out_R2'].append(spl_R2[1])
            metrics.reset()
            clear_output(wait=True)
            # Plot loss and accuracy in subplots
            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))
            ax1.set_title('Loss')
            ax2.set_title('Gradient')
            ax3.set_title('R2')
            ax1.plot(jnp.arange(len(metrics_history[f'train_loss']))*eval_every, metrics_history[f'train_loss'], label='training_loss')
            ax1.plot(jnp.arange(len(metrics_history[f'train_loss']))*eval_every, metrics_history[f'out_loss'], label='out_sample_loss')
            ax2.plot(jnp.arange(len(metrics_history[f'train_loss']))*eval_every, metrics_history[f'train_gradient'], label='training_gradient')
            ax3.plot(jnp.arange(len(metrics_history[f'train_loss']))*eval_every, metrics_history[f'in_R2'], label='training R2')
            ax3.plot(jnp.arange(len(metrics_history[f'train_loss']))*eval_every, metrics_history[f'out_R2'], label='out sample R2')
            
            ax1.legend()
            ax2.legend()
            ax3.legend()
            if interative:
                plt.show()

            print(f"Doing i={i}")
            norm_grads = dot_pytree(grads, grads)**.5
            print(f"initial scaled training loss={training_loss_init/n_train*out_sample_interval} initial out sample={out_sample_init} scaled training loss={cost[0]/n_train*out_sample_interval} out={cost[1]} in_R2={spl_R2[0]} out_R2={spl_R2[1]} grad={norm_grads} spl_sum={spl_sum}")
            
            if i == n_iters-1:
                fig.savefig(f"neural_ipca_{n_tot}_{n_chars}_{n_factors}.pdf", format="pdf", bbox_inches="tight")
        grads = safe_update(grads, loss)
        norm_grads = dot_pytree(grads, grads)**.5
        metrics.update(loss=loss, gradient=norm_grads)
        optimizer.update(alp, grads)
                
    rret = loss_check(alp, ode, RR, ZR, ZZ, n_inss, l2reg,
                      (t0, t_final, n_train, out_sample_interval, n_inner))
    cost, cost_all, spl_sum, denom, spl_R2 = rret

    print(f"Doing i={i}")
    norm_grads = dot_pytree(grads, grads)**.5
    
    print(f"initial scaled training loss={training_loss_init/n_train*out_sample_interval} initial out sample={out_sample_init} scaled training loss={cost[0]/n_train*out_sample_interval} out={cost[1]} in_R2={spl_R2[0]} out_R2={spl_R2[1]} grad={norm_grads}")
    
    return cost, cost_all, spl_sum, denom, spl_R2, alp, norm_grads


def test_synthetic():
    rngs = nnx.Rngs(42)
    key = RandomKey(0)

    rnorm = rngs.params.normal
    # rngs.params.normal

    t0 = 0
    # t_final = .25 # 3 months of data
    n_train = 276
    n_out = 12
    n_time = n_train + n_out
    n_inner = 30
    h = 1./12.
    t_final = n_time*h
    extra_cfg = (t0, t_final, n_time, n_inner)
    
    # n_ins, n_fea = (3000, 1000)
    # n_state = 50

    mean_n_ins = 300
    dev_n_ins = 20

    n_inss = jnp.concatenate([
        jnp.zeros(1),
        jnp.rint(key.uniform(shape=(n_time,),
                             minval=mean_n_ins-dev_n_ins,
                             maxval=mean_n_ins+dev_n_ins))]).astype(jnp.int32).cumsum()
    
    n_chars = (94)
    n_factors = 6
    
    metric_pars = jnp.array([1., .5, 1])

    mnf = Factor((n_chars+1, n_factors), metric_pars)
    Z = rnorm(shape=(n_inss[-1], n_chars))
    W0 = mnf.rand_point(key)

    q, _ = jla.qr(key.randn((n_factors, n_factors)))

    ode = NeuralIpcaODE(mnf, MidPoint, ())
    # generate a model
    model_gen = aMLP(mnf, rngs=rngs, dtype=jnp.float64)
    alp_gen = aMLPManifoldParameters(model_gen, mnf)
    alp_gen.randomize_x_eta(rngs, W0)

    # generate data using the model
    sigma = .5/jnp.sqrt(n_chars*n_factors)
    R = gen_R_data(ode, t0, h, Z, n_inss, alp_gen, rnorm, sigma, n_inner)
    max_ins = int(jnp.diff(n_inss).max())
    RR, ZR, ZZ, X = make_sufficient_stats(R, Z, n_inss, max_ins)
    l2reg = 1e-2
    lr = 1e-3
    
    cost_init, cost_all_init, spl_sum_init, denom_init, spl_R2_init \
        = loss_check(
            alp_gen, ode, RR, ZR, ZZ,
            n_inss, l2reg,
            (t0, t_final, n_train, n_out, n_inner))
    
    val_gen0 = cost_init[1]

    W0a = mnf.rand_point(key)
    model = aMLP(mnf, rngs=rngs, dtype=jnp.float64)
    alp = aMLPManifoldParameters(model, mnf)
    alp.randomize_x_eta(rngs, W0a)
    dalp = flax_random_like(alp_gen, rngs.params.normal)
    
    # dlt = 2.5/jnp.sqrt(n_chars*n_factors)
    dlt = 1.645*.5/jnp.sqrt(n_chars*n_factors)
    alp = flax_add(alp_gen, dalp, 1, dlt)
    
    cost_raw, cost_all_raw, spl_sum_raw, denom_raw, spl_R2_raw \
        = loss_check(
            alp, ode, RR, ZR, ZZ,
            n_inss, l2reg,
            (t0, t_final, n_train, n_out, n_inner))
    val_raw0 = cost_raw[1]
    
    print(val_gen0, val_raw0)
    
    # optimizer = nnx.Optimizer(alp, optax.adam(learning_rate=1e-3),
    #                          wrt=nnx.Param)

    ret = fast_fit_one_period(ode, alp, RR, ZR, ZZ, n_inss,
                              n_factors, n_chars, n_out,
                              n_iters=100, n_inner=n_inner, scale=1.,
                              l2reg=l2reg, lr=lr,
                              eval_every=10, tag='synthetic',
                              interative=True)
    
    cost, cost_all, spl_sum, denom, spl_R2, alp, norm_grads = ret

    jnp.savez("training_scores_synthetic_neural_ipca.npz", *[a for a in ret])
    
    dalp = flax_random_like(alp, rngs.params.normal)
    dlt = 1e-5
    alp1 = flax_add(alp, dalp, 1, dlt)
            
    h = .01
    n_test = 3
    loss, grads, _ = loss_fn(alp, ode,
                             RR[:n_test], ZR[:n_test], ZZ[:n_test],
                             l2reg, (t0, t0+h*n_test, n_test, n_inner))
    
    loss_a = loss_nograd(alp, ode,
                         RR[:n_test], ZR[:n_test], ZZ[:n_test],
                         l2reg, (t0, t0+h*n_test, n_test, n_inner))
    
    loss_a1 = loss_nograd(alp1, ode,
                          RR[:n_test], ZR[:n_test], ZZ[:n_test],
                          l2reg, (t0, t0+h*n_test, n_test, n_inner))
                          
    print((loss_a1[0] - loss_a[0])/dlt)
    print(jax.jvp(lambda alp: loss_nograd(
        alp, ode,
        RR[:n_test], ZR[:n_test], ZZ[:n_test],
        l2reg, (t0, t0+h*n_test, n_test, n_inner))[0],
                  (alp,), (dalp,)))
    print(dot_pytree(grads, dalp))
    
    loss, grads, _ = loss_fn(alp, ode,
                             RR, ZR, ZZ,
                             l2reg, extra_cfg)
    loss_a = loss_nograd(alp, ode,
                         RR, ZR, ZZ,
                         l2reg, extra_cfg)
    
    loss_a1 = loss_nograd(alp1, ode,
                          RR, ZR, ZZ,
                          l2reg, extra_cfg)

    print((loss_a1[0] - loss_a[0])/dlt)
    print(jax.jvp(lambda alp: loss_nograd(alp, ode, RR, ZR, ZZ,
                                          l2reg, extra_cfg)[0], (alp,), (dalp,)))
    print(dot_pytree(grads, dalp))

    rret = loss_check(alp, ode, RR, ZR, ZZ, n_inss, l2reg,
                      (t0, t_final, n_train, n_out, n_inner))
    
    print(rret)
    print(loss)
    print(loss_a[0])
    

def test_real_data():
    import numpy as np
    rngs = nnx.Rngs(42)

    n_inner = 5

    RR = np.load(f"{save_tag}_RR.npy")
    ZR = np.load(f"{save_tag}_ZR.npy")

    ZZ = np.load(f"{save_tag}_ZZ.npy")
    n_inss = np.load(f"{save_tag}_n_inss.npy")

    X = jax.lax.map(
        lambda inputs: jnp.linalg.pinv(inputs[0]) @ inputs[1],
        (ZZ, ZR),
        batch_size=4,
    )

    out_sample_interval = 12

    # n_iter = 100
    n_inner = 30
    
    training_scores = []
    start_idx = 275
    training_limit = (RR.shape[0] - out_sample_interval)
    
    n_chars = ZZ.shape[1]
    metric_pars = jnp.array([1., .5, 1])

    scale = 1.
    next_step = 12
    l2reg = 1e-5
    lr = 1e-3

    n_factors = 6
    mnf = Factor((n_chars+1, n_factors), metric_pars)

    max_iter = 100
    tol = 1e-5
    eval_every = 10
    train_steps = 100
    ode = NeuralIpcaODE(mnf, Euler, ())

    def set_bias(model, bias):
        model.linear1.kernel[...] = jnp.zeros_like(model.linear1.kernel[...])
        model.linear1.bias[...] = jnp.zeros_like(model.linear1.bias[...])
        model.linear2.kernel[...] = jnp.zeros_like(model.linear2.kernel[...])
        model.linear2.bias[...] = jnp.zeros_like(model.linear2.bias[...])
        model.linear3.kernel[...] = jnp.zeros_like(model.linear3.kernel[...])
        model.linear3.bias[...] = bias

    
    for end_idx in range(start_idx, training_limit, next_step):
        print(f"Doing {end_idx}")
        stop = end_idx + 1
        tot_interval = stop + out_sample_interval
    
        gamma, factors, itr, loss, cvg, loss_out, denom, R2 \
            = fit_and_backtest_als(
                X[:tot_interval],
                RR[:tot_interval], ZR[:tot_interval], ZZ[:tot_interval],
                tot_interval-out_sample_interval,
                out_sample_interval, n_factors,  max_iter, tol)
        if False:
            xf_init = jnp.vstack([gamma, jnp.mean(factors, axis=0)])
            model = aMLP(mnf, rngs=rngs, dtype=jnp.float64)
            model.set_zero()
            alp = aMLPManifoldParameters(model, mnf)        
            alp.set_x_eta_0(xf_init, jnp.zeros((n_chars-n_factors, n_factors)))            
        else:
            ts = jnp.arange(stop)/12.
            tmean = ts.mean()
            fmean = jnp.mean(factors, axis=0)
            b = jnp.sum((ts - tmean)[:, None]*(factors - fmean), axis=0)/jnp.sum((ts-tmean)**2)
            a = fmean-b*tmean
            xf_init = jnp.vstack([gamma, a])
            # v_init = mnf.hproj(xf_init, jnp.zeros_like(xf_init).at[-1, :].set(a))
            bias_init = xf_init@(b - fmean*fmean.dot(b)/(1+fmean.dot(fmean)))
            model = aMLP(mnf, rngs=rngs, dtype=jnp.float64)
            set_bias(model, bias_init)
            
            alp = aMLPManifoldParameters(model, mnf)
            alp.set_x_eta_0(xf_init, jnp.zeros((n_chars-n_factors, n_factors)))
        print(R2)
        results = fast_fit_one_period(ode, alp, RR[:tot_interval],
                                      ZR[:tot_interval], ZZ[:tot_interval],
                                      n_inss[:tot_interval+1],
                                      n_factors, n_chars,
                                      out_sample_interval,
                                      train_steps, n_inner, scale, l2reg, lr,
                                      eval_every,
                                      'real_data',
                                      True
                                      )

        cost, cost_all, spl_sum, denom, spl_R2, alp, norm_grads = results
        
        # n_iter = 100
        # break
        training_scores.append(results)
        # do one only for now
        break
