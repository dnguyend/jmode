import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import random, jvp, grad, jit
from jax.scipy.linalg import expm

import optax
from jmode.models.mid_point import MidPoint

from jmode.utils.random import RandomKey
from jmode.utils.utils import sym

from jmode.manifolds.factor import Factor

from jmode.models.geodesic_ipca import (
    FactorGeodesicODE)

from jmode.utils.utils import (grand, make_complement_basis,
                               asym)
from IPython.display import clear_output
import matplotlib.pyplot as plt


jax.config.update("jax_enable_x64", True)


def cz(a):
    return jnp.max(jnp.abs(a))


@jax.jit(static_argnums=(3,))
def fast_cost(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg):
    # i = jnp.clip(        jnp.rint((t - t0) / h).astype(jnp.int32),        0, ZZ.shape[0] - 1,    ) - 1
    # i = jnp.rint(jnp.minimum((t-t0)/h, ZZ.shape[0])).astype(int) - 1
    i = jnp.rint((t-t0)/h).astype(int) - 1
    
    beta = w[:-1, :] @ w[-1, :]
    residual_loss = (RR[i] - 2 * beta @ ZR[i] + beta @ (ZZ[i] @ beta))
    penalty = l2reg * jnp.sum(ode.vector_field(t, w, alp)**2)
    return residual_loss + penalty



def prefactor_geodesics(self, xf, etaf, t):
    """ Geodesics, the formula involves matrices of size 2d

    Parameters
    ----------
    x    : a manifold point
    eta  : tangent vector

    Returns
    ----------
    gamma(1), where gamma(t) is the geodesics at Y in direction eta

    """
    b = xf[-1:, :]
    # b2 = jnp.sum(b*b)
    x = xf[:-1, :]

    etax = etaf[:-1, :]
    etab = etaf[-1:, :]

    p = etax.shape[1]
    K = etax - x @ (x.T @ etax)
    xp, R = jla.qr(K)
    alf = self.metric_pars[1]/self.metric_pars[0]
    A = x.T @ etax
    M = jnp.block([
        [2*alf*A, -R.T],
        [R, jnp.zeros((p, p))]])
    return jnp.vstack(
        [jnp.hstack([x, xp]) @ expm(t*M)[:, :p] @ expm(t*(1-2*alf)*A),
         b+etab*t])

# @jax.jit(static_argnums=(1, 7))
def loss_fn(alp, ode, RR, ZR, ZZ, n_inss, l2reg, extra_cfg):
    """ Objective function
    """
    # l2reg = 1e-2

    t0 = extra_cfg[0]
    t_end = extra_cfg[1]
    n_inner = extra_cfg[-1]
    n_time = n_inss.shape[0] - 1
    h = (t_end - t0)/n_time
    ts = jnp.arange(n_time+1)/n_time*(t_end-t0)
    ret = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   fast_cost(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg),
                                   *jax.grad(fast_cost, argnums=(1, 2))(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg)),
                               lambda t, w, alp: (0, jnp.zeros_like(w), jnp.zeros_like(alp)),
                               ts, n_inner)

    return ret[4], ret[-1], ret[1]


# @jax.jit(static_argnums=1)
def loss_check(alp, cgode, RR, ZR, ZZ, n_inss, l2reg, cfg):
    """ Objective function, but also check with out of sample data
    """
    n1, p = cgode.man.shape
    t0, t_final, n_train, n_out, n_inner = cfg

    h = (cfg[1] - cfg[0])/(n_inss.shape[0]-1)
    y0 = cgode.x_0(alp)
    y = y0[...]
    mu = cgode.initialize_mu()

    t = t0
    spl_sum = jnp.zeros(2)
    cost = jnp.zeros(2)

    def step(carry, inputs):
        y0, y, mu, t, spl_sum, cost = carry
        i, rr, zr, zz = inputs

        y, mu = cgode.forward_step(
            t, t + h, y0, y, mu, alp, n_inner
        )

        beta = y[:-1, :] @ y[-1, :]
        val = rr - 2 * beta @ zr + beta @ zz @ beta
        valcost = val + l2reg * jnp.sum(
            cgode.vector_field(t, y, alp)**2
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
    """
    for i in range(RR.shape[0]):
        y, mu = cgode.forward_step(t, t+h, y0, y, mu, alp, n_inner)
        # f_path, _, _ = fg_path_pay_off(t+h, y, alp)
        beta = y[:-1, :] @ y[-1, :]
        # pos = (i >= n_train).astype(jnp.int32)

        # i1 = jnp.rint((t+h-t0)/h).astype(int) - 1
        # print(i, i1)
        # valcost1 = fast_cost(t+h, y, alp, ode, RR, ZR, ZZ, t0, h, l2reg)
        
        val = (RR[i] - 2 * beta @ ZR[i] + beta @ ZZ[i] @ beta)
        valcost = val + l2reg*jnp.sum(cgode.vector_field(t, y, alp)**2)
        # print(f"{i} {valcost}, {valcost1}")
        
        spl_sum, cost = jax.lax.cond(
            i < n_train,
            lambda: (spl_sum.at[0].add(val),
                     cost.at[0].add(h*valcost)),
            lambda: (spl_sum.at[1].add(val),
                     cost.at[1].add(h*valcost)),
        )

        y0 = y[...]
        t += h
    """
    idx = jnp.arange(RR.shape[0])
    denom = jnp.array([jnp.sum(jnp.where(idx < n_train, RR, 0)),
                       jnp.sum(jnp.where(idx >= n_train, RR, 0))])

    spl_R2 = 1 - spl_sum / denom
    # in_spl_R2 = 1 - spl_sum[0]/RR[:n_train+1]
    # out_spl_R2 = 1 - spl_sum[1]/RR[n_train+1:]

    return cost, cost.sum(), spl_sum, denom, spl_R2


@jax.jit(static_argnums=(1, 7))
def loss_nograd(alp, ode, RR, ZR, ZZ, n_inss, l2reg, extra_cfg):
    """ Objective function
    """
    # l2reg = 1e-2
    t0 = extra_cfg[0]
    t_end = extra_cfg[1]

    n_inner = extra_cfg[-1]
    n_time = n_inss.shape[0] - 1
    h = (t_end - t0)/n_time
    ts = jnp.arange(n_time+1)/n_time*(t_end-t0)
    
    ret = ode.integrate(alp,
                        lambda t, w, alp: (
                            fast_cost(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg),
                            *jax.grad(fast_cost, argnums=(1, 2))(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg)),
                        lambda t, w, alp: (0, jnp.zeros_like(w), jnp.zeros_like(alp)),
                        ts, n_inner)

    return ret[-1], ret[0]



def test():
    key = RandomKey(0)

    # rnorm = nnx.RngStream(rngs)
    # rngs.params.normal

    n = 5
    p = 3
    metric_pars = jnp.array([1., .5, 1.])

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

    qq = mnf.rand_ambient(key)

    def jpolar_jvp2(primals, tangents):
        (q,), (dq,) = primals, tangents
        ei, ev = jla.eigh(q.T@q)
        vsig = jnp.sqrt(ei)
        # sig = ev@(vsig[:, None]*ev.T)
        isig = ev@((1/vsig)[:, None]*ev.T)
        # print(q@sig)
        m = ev.T@(q.T@dq + dq.T@q)@ev
        # dsig = ev@(m/(vsig[:, None] + vsig[None, :]))@ev.T
        return q@isig, dq@isig \
            - q@ev@((1/vsig)[:, None]*(m/(vsig[:, None] + vsig[None, :]))*(1/vsig)[None, :])@ev.T


    z_batch = jnp.ones((1, n+1))
    y_batch = jnp.ones((1, p))

    w0 = mnf.rand_point(key)
    omg = mnf.rand_ambient(key)
    omg1 = mnf.rand_ambient(key)
    omg2 = mnf.rand_ambient(key)

    # grad is nan if dont randomize. Why ? b/c eigenvalues are not distinct
    print(jnp.sum(omg1*mnf.d_approx_nearest_T(omg, omg2)))
    print(jnp.sum(mnf.d_approx_nearest(omg, omg1)[1]*omg2))

    t0 = 0.
    t_final = .5
    n_div = 20
    n_inner = 10
    extra_cfg = (t0, t_final, n_div, n_inner)

    ode = FactorGeodesicODE(mnf, MidPoint, (w0,))

    alp = key.randn((n+1)*2*p)
    # 4. Bind a single optimizer to the joint container
    optimizer = optax.adam(learning_rate=1e-3)
    
    # first - initial point
    gr1 = jax.grad(lambda alp: jnp.sum(ode.vector_field(0., w0, alp)**2))(alp)
    gr2 = ode.da_vector_field_adj(0., w0, alp, 2*ode.vector_field(0., w0, alp))
    # print(gr1.model.linear2.kernel)
    print(cz(gr1 - gr2))

    dlt = 1e-4
    # dalp = aMLPManifoldParameters(model, mnf)
    dalp = key.randn(alp.shape)

    ts = (t_final - t0)/n_div*jnp.arange(n_div+1)

    i_ret = ode.integrate(alp,
                          lambda t, w, alp: (
                              jnp.sum(ode.vector_field(t, w, alp)**2),
                              2*ode.partial_x_vector_field_adj(t, x, alp, ode.vector_field(t, w, alp)),
                              ode.da_vector_field_adj(t, x, alp, 2*ode.vector_field(t, w, alp))),
                          lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                             -2*z_batch.T@(y_batch - z_batch@w),
                                             jax.tree.map(jnp.zeros_like, alp)),
                          ts, n_inner)

    alp1 = alp + dlt*dalp
    # nnx.update(alp1, jax.tree.map(lambda a, b: a+dlt*b, nnx.state(alp),
    #                              nnx.state(dalp)))

    # print(ode.man.d_approx_nearest(alp.ambient_x_0(), jax.jvp(lambda alp: alp.ambient_x_0(), (alp,), (dalp,))[1])[1])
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
                                            ts, n_inner), (alp,), (dalp,)
                  )[1])
    

    print(jax.jvp(lambda alp: ode.integrate(alp,
                                            lambda t, w, alp: (
                                                jnp.sum(ode.vector_field(t, w, alp)**2),
                                                2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                                ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                                            lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                               -2*z_batch.T@(y_batch - z_batch@w),
                                                               jax.tree.map(jnp.zeros_like, alp)),
                                            ts, n_inner), (alp,), (dalp,)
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

    print(ret[-1].dot(dalp))
     
    h = (t_final - t0)/n_div

    print(jax.jvp(lambda alp: ode.integrate(alp,
                                            lambda t, w, alp: (
                                                jnp.sum(ode.vector_field(t, w, alp)**2),
                                                2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                                ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                                            lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                               -2*z_batch.T@(y_batch - z_batch@w),
                                                               jax.tree.map(jnp.zeros_like, alp)),
                                            h*jnp.arange(n_div+1), n_inner), (alp,), (dalp,)
                  )[1])

    ret1 = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   jnp.sum(ode.vector_field(t, w, alp)**2),
                                   2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                   ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                               lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                  -2*z_batch.T@(y_batch - z_batch@w),
                                                  jax.tree.map(jnp.zeros_like, alp)),
                               h*jnp.arange(n_div+1), n_inner)

    print(ret1[-1].dot(dalp))

    
def test_factor_geodesic():
    from jmode.manifolds.grassmann import Grassmann
    n = 5
    p = 3
    gr = Grassmann((n, p))
    key = random.PRNGKey(0)
    x, key = gr.rand_point(key)
    eta, key = gr.rand_vec(key, x)
    
    def ggeo(gr, x, eta):
        n, p = eta.shape
        e_mat = jnp.concatenate(
            [jnp.column_stack([jnp.zeros((p, p)), -eta.T@eta]),
             jnp.column_stack([jnp.eye(p), jnp.zeros((p, p))])])
        return (jnp.column_stack([x, eta]) @ expm(e_mat))[:, :p]
    
    xx = ggeo(gr, x, eta)

    def dggeo(gr, x, eta, t):
        n, p = eta.shape
        e_mat = jnp.concatenate(
            [jnp.column_stack([jnp.zeros((p, p)), -eta.T@eta]),
             jnp.column_stack([jnp.eye(p), jnp.zeros((p, p))])])
        ret0 = (jnp.column_stack([x, eta]) @ expm(t*e_mat))[:, :p]
        ret1 = (jnp.column_stack([x, eta]) @ e_mat @ expm(t*e_mat))[:, :p]
        return ret0, ret1

    print(cz(
        jax.jvp(lambda t: dggeo(gr, x, eta, t)[0], (1.,), (1.,))[1]
        - dggeo(gr, x, eta, 1.)[1]))

    xx1, dxx1 = dggeo(gr, x, eta, 1.)
    # ODE:
    print(cz(eta@(x.T@xx1) - x@(eta.T@xx1) - dxx1))

    eynp = jnp.zeros((n, p)).at[:p, :].set(jnp.eye(p))
    etanp, key = gr.rand_vec(key, eynp)
    
    x1, dx1 = dggeo(gr, eynp, etanp, 1.)
    bb = jnp.zeros((n, n)).at[:, :p].set(etanp).at[:p, :].set(-etanp.T)
    print(cz(bb@x1 - dx1))
    # does it satisfy an


def gen_R_data(self, t0, h, Z, n_inss, alp, key, sigma, n_inner):
    """ Z is characterisitic
    Z is given at points t0 to t_{n-1}
    Gf is combination of (Gamma, factor)
    Gamma is computed at points t0 to t_{n-1}
    noise and Y are at points t1 to t_n
    """
    # t = t0
    # n_ins, n_chars, n_time = Z.shape
    # n_time = n_inss.shape[0] - 1
    # n_chars = Z[0].shape[1]
    ts = t0 + h*jnp.arange(n_inss.shape[0])

    mu = self.initialize_mu()
    Gf0 = self.x_0(alp)
    Gf = Gf0[...]

    R = []

    for i in range(n_inss.shape[0] - 1):
        Zi = Z[n_inss[i]:n_inss[i+1], :]
        R.append(Zi@(Gf[:-1, :]@Gf[-1, :]) + sigma*key.randn(shape=(n_inss[i+1]-n_inss[i], )))
        Gf, mu = self.forward_step(ts[i], ts[i+1], Gf0, Gf, mu, alp, n_inner)
        Gf0 = Gf[...]

    return jnp.concatenate(R)


def test_consolidate():
    key = RandomKey(0)

    t0 = 0
    t_final = .25 # 3 months of data
    n_train = 60
    n_out = 20
    n_time = n_train + n_out
    n_inner = 5
    h = (t_final - t0)/n_time
    extra_cfg = (t0, t_final, n_time, n_inner)
    
    # n_ins, n_fea = (3000, 1000)
    # n_state = 50

    # n_ins, n_fea = (300, 10)
    # n_state = 3

    # allowing
    mean_n_ins = 300
    dev_n_ins = 20
    # append a zero to the beginning for ease of access
    n_inss = jnp.concatenate([
        jnp.zeros(1),
        jnp.rint(key.uniform(shape=(n_time,),
                             minval=mean_n_ins-dev_n_ins,
                             maxval=mean_n_ins+dev_n_ins))]).astype(jnp.int32).cumsum()
    
    tot_n_ins = n_inss[-1]
    
    n_fea = 5
    n_state = 3

    sigma = 1e-1/jnp.sqrt(n_fea*n_state)

    metric_pars = jnp.array([1., .5, 1])

    mnf = Factor((n_fea+1, n_state), metric_pars)
    Z = key.randn(shape=(tot_n_ins, n_fea))
    Gfbase = mnf.rand_point(key)
    Gf0a = mnf.rand_point(key)

    Omg = mnf.rand_ambient(key)
    q, _ = jla.qr(key.randn((n_state, n_state)))

    ode = FactorGeodesicODE(mnf, MidPoint, (Gfbase,))
    # cgode = cgipca.FactorGeodesicODE(mnf, MidPoint, (Gfbase,))
    
    # generate some parameters
    def gen_alpha(key):
        alp_tmp = key.randn(2*n_state*(n_fea+1))
        alp_x_0 = mnf.approx_nearest(Gfbase + 0.1*alp_tmp[:n_state*(n_fea+1)].reshape(mnf.shape))
        alp_eta_0 = mnf.hproj(alp_x_0, alp_tmp[:n_state*(n_fea+1)].reshape(mnf.shape))
        return jnp.concatenate([alp_x_0.reshape(-1), alp_eta_0.reshape(-1)])

    alp_gen = gen_alpha(key)

    l2reg = .1
    # generate data using the model
    # self, t0, h, Z, n_inss, alp, key, sigma, n_inner
    R = gen_R_data(ode, t0, h, Z, n_inss, alp_gen, key, sigma, n_inner)

    max_ins = int(jnp.diff(n_inss).max())
    RR, ZR, ZZ, X = make_sufficient_stats(R, Z, n_inss, max_ins)
    
    ts_gen = (t_final - t0)/n_time*jnp.arange(n_time+1)
    
    ret = loss_fn(alp_gen, ode, RR, ZR, ZZ, n_inss, l2reg, extra_cfg)
    ret_v = loss_nograd(alp_gen, ode, RR, ZR, ZZ, n_inss, l2reg, extra_cfg)
    
    check_gen = loss_check(alp_gen, ode, RR, ZR, ZZ, n_inss, l2reg, (t0, t_final, n_train, n_out, n_inner))
    
    val_gen0 = check_gen[0][1]

    Gf0a = mnf.rand_point(key)
    alp = jnp.concatenate([Gf0a.ravel(), mnf.rand_hvec(key, Gf0a).ravel()])
    
    optimizer = optax.adam(learning_rate=5e-2)
    opt_state = optimizer.init(alp)

    check_raw = loss_check(alp, ode, RR, ZR, ZZ, n_inss, l2reg, (t0, t_final, n_train, n_out, n_inner))
    val_raw0 = check_raw[0][1]
    
    print(val_gen0, val_raw0)

    # cost_init, cost_all_init, spl_sum_init, denom_init, spl_R2_init \
    #    = loss_check_fast(
    #        alp, ode, RR, ZR, ZZ,
    #        n_inss, l2reg,
    #        (t0, t_final, n_train, out_sample_interval, n_inner))
    training_loss_init = check_raw[0][0]
    out_sample_init = check_raw[0][1]

    dlt = 1e-4
    retbc = ode.integrate(alp,
                          lambda t, w, alp: (
                              fast_cost(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg),
                              *jax.grad(fast_cost, argnums=(1, 2))(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg)),
                          lambda t, w, alp: (0, jnp.zeros_like(w), jnp.zeros_like(alp)),
                          jnp.arange(n_time+1)/n_time*(t_final-t0), n_inner)
    gretb = ode.adjoint_gradient(alp,
                                 lambda t, w, alp: (
                                     fast_cost(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg),
                                     *jax.grad(fast_cost, argnums=(1, 2))(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg)),
                                 lambda t, w, alp: (0, jnp.zeros_like(w), jnp.zeros_like(alp)),
                                 jnp.arange(n_time+1)/n_time*(t_final-t0), n_inner)
    
    dalp = key.randn(alp.shape)
    print(jax.jvp(lambda alp: ode.integrate(
        alp,
        lambda t, w, alp: (
            fast_cost(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg),
            *jax.grad(fast_cost, argnums=(1, 2))(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg)),
        lambda t, w, alp: (0, jnp.zeros_like(w), jnp.zeros_like(alp)),
        jnp.arange(n_time+1)/n_time*(t_final-t0), n_inner)[-1],
            (alp,), (dalp,))[1])

    print(gretb[-1].dot(dalp))

    out_sample_interval = n_out
    # train a few steps
    for i in range(50):
        # train_step(alp, optimizer, ode, R: jnp.ndarray, Z: jnp.ndarray, n_inss, cfg):
        """ restrict R, Z, n_inss to training period only.
        """

        # loss, norm_grads, alp = train_step(alp, optimizer, opt_state, ode, R[:n_inss[n_train]], Z[:n_inss[n_train], :],
        #                                   n_inss[:n_train],
        #                                   (t0, t0+h*n_train, n_train, n_inner))
        loss, grads, y_final = loss_fn(
            alp, ode, RR[:n_train],
            ZR[:n_train], ZZ[:n_train],
            n_inss[:n_train], l2reg,
            (t0, t0+h*n_train, n_train, n_inner))
        # x0 = ode.x_0(alp)
        # dx0new = ode.man.hproj(x0, grads[:n1*p].reshape(n1, p))
        # vfnew = ode.man.hproj(x0, dx0new + grads[n1*p:].reshape(n1, p))
        # grads = jnp.concatenate([dx0new.ravel(), vfnew.ravel()])
        # grads = safe_update(grads, loss)
    
        # print(grads)
        # print(alp)

        # print(loss)
        if i % 5 == 0:
            rret = loss_check(alp, ode, RR, ZR, ZZ, n_inss, l2reg,
                              (t0, t_final, n_train, n_out, n_inner))
            cost, cost_all, spl_sum, denom, spl_R2 = rret

            print(f"Doing i={i}")
            print(f"initial scaled training loss={training_loss_init/n_train*out_sample_interval} initial out sample={out_sample_init} scaled training loss={cost[0]/n_train*out_sample_interval} out={cost[1]} in_R2={spl_R2[0]} out_R2={spl_R2[1]} grad={jla.norm(grads)}")

        updates, opt_state = optimizer.update(grads, opt_state, alp)
        alp = optax.apply_updates(alp, updates)
            
    rret = loss_check(alp, ode, RR, ZR, ZZ, n_inss, l2reg, (t0, t_final, n_train, n_out, n_inner))
    cost, cost_all, spl_sum, denom, spl_R2 = rret
    
    print(f"Doing i={i}")
    print(f"initial scaled training loss={training_loss_init/n_train*out_sample_interval} initial out sample={out_sample_init} scaled training loss={cost[0]/n_train*out_sample_interval} out={cost[1]} in_R2={spl_R2[0]} out_R2={spl_R2[1]} grad={jla.norm(grads)}")



def fast_fit_one_period(ode, alp, RR, ZR, ZZ, n_inss, n_factors, n_chars,
                        out_sample_interval,
                        n_iters, n_inner, scale, l2reg, lr,
                        eval_every, tag):

    n_tot = n_inss.shape[0] - 1
    n_train = n_tot - out_sample_interval

    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(alp)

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

    metrics_history = {
      'train_loss': [],
      'out_loss': [],
      'train_gradient': [],
      'in_R2': [],
      'out_R2': []
    }

    # metrics_history[f'train_loss'].append(loss)
    # metrics_history[f'train_gradient'].append(jla.norm(grads))
    # metrics_history['out_loss'].append(cost_init[1]*n_train/out_sample_interval)
    # metrics_history['in_R2'].append(spl_R2_init[0])
    # metrics_history['out_R2'].append(spl_R2_init[1])
    
    metrics = {'train_loss': [],
               'train_gradient': []}
    for i in range(n_iters):
        loss, grads, _ = loss_fn(alp, ode,
                                 RR[:n_train], ZR[:n_train], ZZ[:n_train],
                                 n_inss[:n_train+1],
                                 l2reg, train_cfg)

        metrics['train_loss'].append(loss)
        metrics['train_gradient'].append(jla.norm(grads))
        # print(loss)
        if i == 0 or ((i+1) % eval_every == 0):
            rret = loss_check(
                alp, ode, RR, ZR, ZZ,
                n_inss, l2reg, check_cfg)
            cost, cost_all, spl_sum, denom, spl_R2 = rret
            
            metrics_history['train_loss'].append(jnp.mean(jnp.array(metrics['train_loss'])))
            metrics_history['train_gradient'].append(jnp.mean(jnp.array(metrics['train_gradient'])))
            metrics_history['out_loss'].append(cost[1]*n_train/out_sample_interval)
            metrics_history['in_R2'].append(spl_R2[0])
            metrics_history['out_R2'].append(spl_R2[1])
            metrics = {'train_loss': [],
                       'train_gradient': []}
            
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
            # plt.show()

            print(f"Doing i={i}")
            norm_grads = jla.norm(grads)
            print(f"initial scaled training loss={training_loss_init/n_train*out_sample_interval} initial out sample={out_sample_init} scaled training loss={cost[0]/n_train*out_sample_interval} out={cost[1]} in_R2={spl_R2[0]} out_R2={spl_R2[1]} grad={norm_grads} spl_sum={spl_sum}")
            
            if i >= n_iters-1:
                fig.savefig(f"geodesic_ipc_{tag}_{n_tot}_{n_chars}_{n_factors}.pdf", format="pdf", bbox_inches="tight")
        # grads = safe_update(grads, loss)
        norm_grads = jla.norm(grads)
        metrics.update(loss=loss, gradient=norm_grads)
        # optimizer.update(alp, grads)
        updates, opt_state = optimizer.update(grads, opt_state, alp)
        alp = optax.apply_updates(alp, updates)        
                
    rret = loss_check(alp, ode, RR, ZR, ZZ, n_inss, l2reg,
                      (t0, t_final, n_train, out_sample_interval, n_inner))
    cost, cost_all, spl_sum, denom, spl_R2 = rret
    print(f"Doing i={i}")
    norm_grads = jla.norm(grads)
    print(f"initial scaled training loss={training_loss_init/n_train*out_sample_interval} initial out sample={out_sample_init} scaled training loss={cost[0]/n_train*out_sample_interval} out={cost[1]} in_R2={spl_R2[0]} out_R2={spl_R2[1]} grad={norm_grads} spl_sum={spl_sum}")
    
    return cost, cost_all, spl_sum, denom, spl_R2, alp, norm_grads, metrics_history
    

def ofast_fit_one_period(ode, alp, RR, ZR, ZZ, n_inss, n_factors, n_chars,
                         out_sample_interval,
                         n_iters, n_inner, scale, l2reg, lr):

    # xf_init = mnf.rand_point(key)
    # alp = jnp.concatenate([xf_init.ravel(), mnf.rand_hvec(key, xf_init).ravel()])
    n_tot = n_inss.shape[0] - 1
    n_train = n_tot - out_sample_interval

    # ode = FactorGeodesicODE(mnf, MidPoint, (None,))
    # mnf = ode.man
    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(alp)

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

    for i in range(n_iters):
        # train_step(alp, optimizer, ode, R: jnp.ndarray, Z: jnp.ndarray, n_inss, cfg):
        """ restrict to training period only.
        """
        # jax.config.update("jax_log_compiles", True)
        # print("Starting call", flush=True)
        loss, grads, y_final = loss_fn(
            alp, ode, RR, ZR, ZZ,
            n_inss[:n_train+1], l2reg,
            (t0, t0+h*n_train, n_train, n_inner))

        # result
        # jax.block_until_ready(result)
        # print("Finished", flush=True)
        # print(f"Doing iter={i}")
        
        if i % 5 == 0:
            rret = loss_check(alp, ode, RR, ZR, ZZ,
                              n_inss, l2reg,
                              (t0, t_final, n_train,
                               out_sample_interval, n_inner))

            cost, cost_all, spl_sum, denom, spl_R2 = rret
            
            print(f"Doing i={i}")
            print(f"initial scaled training loss={training_loss_init/n_train*out_sample_interval} initial out sample={out_sample_init} scaled training loss={cost[0]/n_train*out_sample_interval} out={cost[1]} in_R2={spl_R2[0]} out_R2={spl_R2[1]} grad={jla.norm(grads)} spl_sum={spl_sum}")

        updates, opt_state = optimizer.update(grads, opt_state, alp)
        alp = optax.apply_updates(alp, updates)
            
    rret = loss_check(alp, ode, RR, ZR, ZZ, n_inss, l2reg,
                      (t0, t_final, n_train, out_sample_interval, n_inner))
    cost, cost_all, spl_sum, denom, spl_R2 = rret

    print(f"Doing i={i}")
    print(f"initial scaled training loss={training_loss_init/n_train*out_sample_interval} initial out sample={out_sample_init} scaled training loss={cost[0]/n_train*out_sample_interval} out={cost[1]} in_R2={spl_R2[0]} out_R2={spl_R2[1]} grad={jla.norm(grads)}")
    
    return cost, cost_all, spl_sum, denom, spl_R2, alp, jla.norm(grads)


def fast_fit_lbfgs(mnf, alp, RR, ZR, ZZ, n_inss, n_factors, n_chars,
                   out_sample_interval,
                   n_iters, n_inner, scale, l2reg, lr):
    """ Does not work 
    """

    # xf_init = mnf.rand_point(key)
    # alp = jnp.concatenate([xf_init.ravel(), mnf.rand_hvec(key, xf_init).ravel()])
    n_tot = n_inss.shape[0] - 1
    n_train = n_tot - out_sample_interval

    ode = FactorGeodesicODE(mnf, MidPoint, (None,))
    # optimizer = optax.adam(learning_rate=lr)
    optimizer = optax.lbfgs(
        memory_size=6,
        linesearch=optax.scale_by_backtracking_linesearch(
            max_backtracking_steps=20
        )
    )
    
    opt_state = optimizer.init(alp)

    t0 = 0.
    h = scale/12.
    t_final = (n_tot+1)*scale/12.

    cost_init, cost_all_init, spl_sum_init, denom_init, spl_R2_init \
        = loss_check_fast(
            alp, ode, RR, ZR, ZZ,
            n_inss, l2reg,
            (t0, t_final, n_train, out_sample_interval, n_inner))
    training_loss_init = cost_init[0]
    out_sample_init = cost_init[1]
    
    for i in range(n_iters):
        # train_step(alp, optimizer, ode, R: jnp.ndarray, Z: jnp.ndarray, n_inss, cfg):
        """ restrict to training period only.
        """
        loss, grads, y_final = loss_fn_fast(
            alp, ode, RR, ZR, ZZ,
            n_inss[:n_train+1], l2reg,
            (t0, t0+h*n_train, n_train, n_inner))
        
        if i % 5 == 0:
            rret = loss_check_fast(alp, ode, RR, ZR, ZZ,
                                   n_inss, l2reg,
                                   (t0, t_final, n_train,
                                    out_sample_interval, n_inner))

            cost, cost_all, spl_sum, denom, spl_R2 = rret
            
            print(f"Doing i={i}")
            print(f"initial scaled training loss={training_loss_init/n_train*out_sample_interval} initial out sample={out_sample_init} scaled training loss={cost[0]/n_train*out_sample_interval} out={cost[1]} in_R2={spl_R2[0]} out_R2={spl_R2[1]} grad={jla.norm(grads)} spl_sum={spl_sum}")

        # updates, opt_state = optimizer.update(grads, opt_state, alp)
        # alp = optax.apply_updates(alp, updates)
        updates, opt_state = optimizer.update(
            grads,
            opt_state,
            alp,
            value=loss,
            grad=grads,
            value_fn=lambda alp: loss_nograd_fast(alp,
                                                  ode, RR, ZR, ZZ, l2reg,
                                                  (t0, t0+h*n_train, n_train, n_inner))[0])
        alp = optax.apply_updates(alp, updates)
            
    rret = loss_check_fast(alp, ode, RR, ZR, ZZ, n_inss, l2reg,
                           (t0, t_final, n_train, out_sample_interval, n_inner))
    cost, cost_all, spl_sum, denom, spl_R2 = rret

    print(f"Doing i={i}")
    print(f"initial scaled training loss={training_loss_init/n_train*out_sample_interval} initial out sample={out_sample_init} scaled training loss={cost[0]/n_train*out_sample_interval} out={cost[1]} in_R2={spl_R2[0]} out_R2={spl_R2[1]} grad={jla.norm(grads)} spl_sum={spl_sum}")
    
    return cost, cost_all, spl_sum, denom, spl_R2, alp, jla.norm(grads)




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


def test_market_data_fast():
    """ Initialization: using Gamma and average f.
    This is exactly how we use to forecast - giving us the out sample R2
    However, in sample R2 is |R_i - Z_i Gamma f_i|^2/R_i so in sample
    R_2 is different.
    """
    import numpy as np
    data_file = "/home/dnguyen/dev/ipca-code/reports/ipca_panels.npz"
    
    with np.load(data_file, allow_pickle=False) as data:
        Z = jnp.asarray(data["Z"])
        R = jnp.asarray(data["R"])
        n_inss = data["n_inss"]          # Keep boundaries on CPU for slicing
        month_years = data["month_years"]  # String labels stay in NumPy

    max_ins = int(jnp.diff(np.asarray(n_inss)).max())
    RR, ZR, ZZ, X = make_sufficient_stats(R, Z, n_inss, max_ins)
    train_start = '1987-12'
    validate_interval = 0
    out_sample_interval = 12

    n_iters = 100
    n_inner = 10
    F_ymu_tol = 1e-10
    
    training_scores = {}
    start_idx = jnp.where(month_years == train_start)[0][0]
    training_limit = (month_years.shape[0] - validate_interval
                      - out_sample_interval)
    
    n_chars = Z.shape[1]
    metric_pars = jnp.array([1., .5, 1])
    # key = RandomKey(0)

    scale = 1.
    next_step = 12
    l2reg = 5e-1
    lr = 1e-3

    n_factors = 6
    mnf = Factor((n_chars+1, n_factors), metric_pars)

    max_iter = 100
    tol = 1e-5

    print(month_years[276])
    print(month_years[635])
    ode = FactorGeodesicODE(mnf, MidPoint, (None,))
    ode.tol = F_ymu_tol
    eval_every = 10
    
    for end_idx in range(start_idx, training_limit, next_step):
        stop = end_idx + 1
        tot_interval = stop + validate_interval + out_sample_interval
        print(f"doing {stop}")
        gamma, factors, itr, loss, cvg, loss_out, denom, R2 \
            = fit_and_backtest_als(
                X[:tot_interval],
                RR[:tot_interval], ZR[:tot_interval], ZZ[:tot_interval],
                tot_interval-out_sample_interval,
                out_sample_interval, n_factors,  max_iter, tol)
        print(R2)
        xf_init = jnp.vstack([gamma, jnp.mean(factors, axis=0)])

        alp = jnp.concatenate([xf_init.ravel(), jnp.zeros(n_factors*(n_chars+1))])
            
        results = fast_fit_one_period(ode, alp, RR[:tot_interval],
                                      ZR[:tot_interval], ZZ[:tot_interval],
                                      n_inss[:tot_interval+1],
                                      n_factors, n_chars,
                                      out_sample_interval,
                                      n_iters, n_inner, scale, l2reg, lr,
                                      eval_every, 'marketdata')
        cost, cost_all, spl_sum, denom, spl_R2, alp, norm_grads, metrics_history = results
        training_scores[int(end_idx)] = (results, R2)
        # if end_idx == start_idx + 1:
        #    break

    jnp.savez("training_scores.npz", **{
        str(k): v for k, v in training_scores.items()
    })

    import pickle

    with open("training_scores.pkl", "wb") as file:
        pickle.dump(jax.device_get(training_scores), file)

    with open("training_scores.pkl", "rb") as file:
        recover = pickle.load(file)
    
    in_R2 = []
    out_R2 = []
    for (j, val) in training_scores.items():
        in_R2.append(val[1])
        out_R2.append(val[0][-3])

    in_R2 = jnp.array(in_R2)
    out_R2 = jnp.array(out_R2)

    print(jnp.mean(in_R2, axis=0))
    print(jnp.mean(out_R2, axis=0))
    # print(val[1][-1], val[0][-1][-1])



def test_synthetic():
    """ Conculsion. THere are
    """
    key = RandomKey(0)

    t0 = 0
    # t_final = .25 # 3 months of data
    n_train = 276
    n_out = 12
    n_time = n_train + n_out
    n_inner = 10
    h = 1/12.
    t_final = n_time*h
    extra_cfg = (t0, t_final, n_time, n_inner)
    
    # n_ins, n_fea = (3000, 1000)
    # n_state = 50
    n_iters = 100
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
    Z = key.randn(shape=(n_inss[-1], n_chars))
    W0 = mnf.rand_point(key)
    W0a = mnf.rand_point(key)

    q, _ = jla.qr(key.randn((n_factors, n_factors)))

    ode = FactorGeodesicODE(mnf, MidPoint, ())

    def gen_alpha(key):
        alp_tmp = key.randn(2*n_factors*(n_chars+1))
        alp_x_0 = mnf.approx_nearest(W0 + 0.01/jla.norm(alp_tmp)*alp_tmp[:n_factors*(n_chars+1)].reshape(mnf.shape))
        alp_eta_0 = mnf.hproj(alp_x_0, alp_tmp[:n_factors*(n_chars+1)].reshape(mnf.shape))
        return jnp.concatenate([alp_x_0.reshape(-1), alp_eta_0.reshape(-1)])

    alp_gen = gen_alpha(key)

    l2reg = 0e-6
    sigma = 1e-1/jnp.sqrt(n_chars*n_factors)
    
    R = gen_R_data(ode, t0, h, Z, n_inss, alp_gen, key, sigma, n_inner)
    
    max_ins = int(jnp.diff(n_inss).max())
    RR, ZR, ZZ, X = make_sufficient_stats(R, Z, n_inss, max_ins)

    cost_init, cost_all_init, spl_sum_init, denom_init, spl_R2_init \
        = loss_check(
            alp_gen, ode, RR, ZR, ZZ,
            n_inss, l2reg,
            (t0, t_final, n_train, n_out, n_inner))

    loss, grads, y_final = loss_fn(alp_gen, ode, RR, ZR, ZZ, n_inss, l2reg,
                                   (t0, t_final, n_train, n_out, n_inner))

    print(cost_init, spl_R2_init, loss, jla.norm(grads))
    
    val_gen0 = cost_init[1]

    Gf0a = mnf.rand_point(key)
    alp = jnp.concatenate([Gf0a.ravel(), mnf.rand_hvec(key, Gf0a).ravel()])    
    
    cost_raw, cost_all_raw, spl_sum_raw, denom_raw, spl_R2_raw \
        = loss_check(
            alp, ode, RR, ZR, ZZ,
            n_inss, l2reg,
            (t0, t_final, n_train, n_out, n_inner))
    val_raw0 = cost_raw[1]
    
    print(val_gen0, val_raw0)

    # stop = end_idx + 1
    # tot_interval = stop + validate_interval + out_sample_interval
    # print(f"doing {stop}")
    eval_every = 10
    gamma, factors, itr, loss, cvg, loss_out, denom, R2 \
        = fit_and_backtest_als(
            X[:n_time],
            RR[:n_time], ZR[:n_time], ZZ[:n_time],
            n_train,
            n_out, n_factors,  100, 1e-5)
    print(R2)

    xf_init = jnp.vstack([gamma, jnp.mean(factors, axis=0)])
    alp = jnp.concatenate([xf_init.ravel(), jnp.zeros(n_factors*(n_chars+1))])
    
    lr = 1e-1

    ret = fast_fit_one_period(ode, alp, RR, ZR, ZZ, n_inss, n_factors, n_chars,
                              n_out,
                              n_iters, n_inner=n_inner, scale=1.,
                              l2reg=l2reg, lr=lr,
                              eval_every=eval_every,
                              tag='sythetic'
                              )

    cost, cost_all, spl_sum, denom, spl_R2, alp, norm_grads, metrics_history = ret


    lr = 1e-2
    n_iters = 50
    ret = fast_fit_one_period(ode, alp, RR, ZR, ZZ, n_inss, n_factors, n_chars,
                              n_out,
                              n_iters, n_inner=n_inner, scale=1.,
                              l2reg=l2reg, lr=lr,
                              eval_every=eval_every
                              )

    cost, cost_all, spl_sum, denom, spl_R2, alp, norm_grads, metrics_history = ret
    
    lr = 1e-3
    n_iters = 500
    ret = fast_fit_one_period(ode, alp, RR, ZR, ZZ, n_inss, n_factors, n_chars,
                              n_out,
                              n_iters, n_inner=n_inner, scale=1.,
                              l2reg=l2reg, lr=lr,
                              eval_every=eval_every                              
                              )
        
    cost, cost_all, spl_sum, denom, spl_R2, alp, norm_grads, metrics_history = ret

    xf_init = jnp.vstack([gamma, jnp.mean(factors, axis=0)])
    alpg = jnp.concatenate([xf_init.ravel(), jnp.zeros(n_factors*(n_chars+1))])
    dalp = key.randn(alp.shape)
    alpg += .1*dalp

    lr = 1e-3
    n_iters = 50
    retg = fast_fit_one_period(ode, alpg, RR, ZR, ZZ, n_inss, n_factors, n_chars,
                               n_out,
                               n_iters, n_inner=n_inner, scale=1.,
                               l2reg=l2reg, lr=lr,
                               eval_every=eval_every                               
                               )
        
    gcost, gcost_all, gspl_sum, gdenom, gspl_R2, galp, gnorm_grads = retg


    alp_g1 = alp_gen.copy()
    dalp = key.randn(alp.shape)
    alp_g1 += .1*dalp
    
    lr = 1e-3
    n_iters = 100
    
    retg1 = fast_fit_one_period(ode, alp_g1, RR, ZR, ZZ, n_inss, n_factors, n_chars,
                                n_out,
                                n_iters, n_inner=n_inner, scale=1.,
                                l2reg=l2reg, lr=lr,
                                eval_every=eval_every
                                )

    gcost1, gcost_all1, gspl_sum1, gdenom1, gspl_R21, alp_g1, gnorm_grads1, metrics_history = retg1


    dalp = key.randn(alp.shape)
    dlt = 1e-5
    alp1 = alp + dlt*dalp
            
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
    print(grads.dot(dalp))
    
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
    print(grads.dot(dalp))

    rret = loss_check(alp, ode, RR, ZR, ZZ, n_inss, l2reg,
                      (t0, t_final, n_train, n_out, n_inner))
    
    print(rret)
    print(loss)
    print(loss_a[0])

    



def jk():    
    """
        xf_init = jnp.vstack([gamma, jnp.mean(factors, axis=0)])
        alp = jnp.concatenate([xf_init.ravel(), jnp.zeros(n_factors*(n_chars+1))])
        results_lbfgs = fast_fit_lbfgs(
            mnf, alp,
            RR[:tot_interval],
            ZR[:tot_interval], ZZ[:tot_interval],
            n_inss[:tot_interval+1],
            n_factors, n_chars,
            out_sample_interval,
            n_iter, n_inner, scale, l2reg, lr)
    """
        

