import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import random, jvp, grad

from jmode.utils.utils import (tdot, complement_basis_for_vector,
                               tTdot, esqrtm)

from jmode.utils.random import RandomKey

from jmode.manifolds.diag_hypersurface import (DiagHypersurface,
                                               TangentDiagHypersurface)

from jmode.models.hypersurface_jacobi_field import HypersurfaceJacobiField
from jmode.models.mid_point import MidPoint

jax.config.update("jax_enable_x64", True)


def cz(a):
    return jnp.max(jnp.abs(a))


def testDiag():
    n = 5
    p = 3
    # key = random.PRNGKey(0)
    key = RandomKey(0)

    dhf = DiagHypersurface(1+.2*jnp.arange(n), p)

    x = dhf.rand_point(key)
    v = dhf.rand_vec(key, x)
    omg = dhf.rand_ambient(key)
    omg1 = dhf.rand_ambient(key)
    print(dhf.inner_ambient(omg1, dhf.aff_proj_T(x, omg)))
    print(dhf.inner_ambient(omg, dhf.aff_proj(x, omg1)))
    
    print(jax.jvp(lambda x: dhf.aff_proj(x, omg), (x,), (v,))[1] \
          - dhf.d_aff_proj(x, v, omg))
    print(dhf.d_aff_proj(x, v, omg).dot(omg1)
          - dhf.d_aff_proj_T(x, v, omg1).dot(omg))

    print(dhf.d_aff_proj(x, v, omg).dot(omg1))
    print(v.dot(dhf.x_aff_proj(x, omg1, omg)))

    a = key.randn((1,))

    print(cz(dhf.constraint(x)))

    ss = dhf.n_func(x, a)
    print(cz(dhf.d_constraint(x, ss) - a))
    print(jnp.sum(dhf.n_func(x, a)*omg))
    print(jnp.sum(a*dhf.n_func_adj(x, omg)))

    print(jnp.sum(dhf.d_constraint_adj(x, a)*omg))
    print(jnp.sum(dhf.d_constraint(x, omg)*a))

    print(dhf.d_n_func(x, a, v)
          - jax.jvp(lambda x: dhf.n_func(x, a), (x,), (v,))[1])

    print(jnp.sum(dhf.d_n_func(x, v, a)*omg))
    print(jnp.sum(dhf.x_n_func(x, omg, a)*v))

    tdhf = TangentDiagHypersurface(1+.2*jnp.arange(n), p)
    xv = tdhf.rand_point(key)

    print(dhf.constraint(xv[:, 0]))
    print(cz(dhf.aff_proj(xv[:, 0], xv[:, 1]) - xv[:, 1]))
    print(tdhf.constraint(xv))
    omgv = tdhf.rand_ambient(key)
    print(jax.jvp(lambda xv: tdhf.constraint(xv), (xv,), (omgv,))[1]
          - tdhf.d_constraint(xv, omgv))

    ab = key.randn((2,))
    print(tdhf.d_constraint(xv, tdhf.n_func(xv, ab)) - ab)
    print(cz(tdhf.aff_proj(xv, omgv)
             - tdhf.aff_proj(xv, tdhf.aff_proj(xv, omgv))))

    print(
        dhf.d_constraint(xv[:, 0], tdhf.aff_proj(xv, omgv)[:, 1]) \
        + jax.jvp(lambda x: dhf.d_constraint(x, xv[:, 1]), (xv[:, 0],),
                  (tdhf.aff_proj(xv, omgv)[:, 0],))[1])
    
    # tdhf.n_func(xv, ab)
    print(jnp.sum(tdhf.n_func(xv, ab)*omgv))
    print(tdhf.n_func_adj(xv, omgv).dot(ab))


    


def compareSim():
    n = 5
    key = RandomKey(0)

    p = 4
    tdhf = TangentDiagHypersurface(1+.2*jnp.arange(n), p)

    t0 = 0.
    t_final = .5
    n_div = 50

    h = t_final/n_div
    n_inner = 10
    
    a_drift = key.randn((n,))
    a_x = key.randn((n,))
    alp = jnp.abs(jnp.concatenate([a_drift, a_x]))
    dalp = key.randn(alp.shape)

    # params = alp, t_final, n_div

    x0 = tdhf.base.rand_point(key)
    xT = tdhf.base.rand_point(key)

    hjf_ode = HypersurfaceJacobiField(
        tdhf, MidPoint, static_pars=(x0,))

    xv = tdhf.rand_point(key)
    dw = key.randn(xv.shape)

    xiv = tdhf.aff_proj(xv, dw)
    vf = hjf_ode.vector_field(0., xv, alp)
    print(cz(hjf_ode.man.aff_proj(xv, vf) - vf))

    ysolve, musolve = hjf_ode.forward_step(t0, h, xv, xv.copy(), jnp.zeros(2), alp, 10)
    xv0, musolve_0 = hjf_ode.backward_step(t0+h, h, ysolve.copy(), ysolve, jnp.zeros(2), alp, 10)

    print(cz(xv0 - xv))

    # check:
    print((ysolve - xv)/h)
    print(hjf_ode.vector_field(t0, xv, alp))
    
    print(hjf_ode.da_x_0(alp, dalp) -
          jax.jvp(lambda alp: hjf_ode.x_0(alp), (alp,), (dalp,))[1])

    print(jax.grad(lambda alp: jnp.sum(hjf_ode.x_0(alp)*dw))(alp) \
          - hjf_ode.da_x_0_T(alp, dw))

    ret = hjf_ode.dxa_vector_field(t0, xv, alp, dw, dalp)
    print(ret[1] -
          jax.jvp(lambda xv: hjf_ode.vector_field(t0, xv, alp), (xv,), (dw,))[1])

    print(ret[2] -
          jax.jvp(lambda alp: hjf_ode.vector_field(t0, xv, alp), (alp,), (dalp,))[1])

    print(jax.grad(lambda xv: hjf_ode.man.inner_ambient(
        hjf_ode.vector_field(t0, xv, alp), dw))(xv)
          - hjf_ode.partial_x_vector_field_adjoint(t0, xv, alp, dw))

    print(hjf_ode.da_vector_field_adjoint(t0, xv, alp, dw)
          - jax.grad(lambda alp: hjf_ode.man.inner_ambient(
              hjf_ode.vector_field(t0, xv, alp), dw))(alp))
    
    
    # try to integrate.
    extra_cfg = (t0, t_final, n_div, n_inner)
    
    i_ret = hjf_ode.integrate(
        alp,
        None,
        lambda t, w, alp: (jnp.sum((w[:, 0] - xT)**2),
                           jnp.column_stack([2*(w[:, 0] - xT), jnp.zeros_like(w[:, 1])]),
                           jnp.zeros_like(alp)),
        extra_cfg)

    print(jax.jvp(lambda alp: hjf_ode.integrate(
        alp,
        None,
        lambda t, w, alp: (jnp.sum((w[:, 0] - xT)**2),
                           jnp.column_stack([2*(w[:, 0] - xT), jnp.zeros_like(w[:, 1])]),
                           jnp.zeros_like(alp)),
        extra_cfg), (alp,), (dalp,))[1])

    
    aret = hjf_ode.adjoint_gradient(
        alp,
        None,
        lambda t, w, alp: (jnp.sum((w[:, 0] - xT)**2),
                           jnp.column_stack([2*(w[:, 0] - xT), jnp.zeros_like(w[:, 1])]),
                           jnp.zeros_like(alp)),
        extra_cfg)

    print(aret[-1].dot(dalp))

    def euclidean_dist_cost(v):
        ret = hjf_ode.adjoint_gradient(
            jnp.concatenate([jnp.zeros(n), v]),
            None,
            lambda t, w, alp: (jnp.sum((w[:, 0] - xT)**2),
                               jnp.column_stack([2*(w[:, 0] - xT), jnp.zeros_like(w[:, 1])]),
                               jnp.zeros_like(alp)),
            extra_cfg)
        return ret[4], ret[9][n:]
    
    from jaxopt import ProjectedGradient
    pg = ProjectedGradient(
        fun=euclidean_dist_cost,
        projection=lambda omg, hyper_param: hjf_ode.man.base.aff_proj(hyper_param, omg),
        value_and_grad=True
    )

    state = pg.run(jnp.zeros(n), hjf_ode.x_0_base)
    alp_solve = jnp.concatenate([jnp.zeros(n), state.params])
    ret_y = hjf_ode.integrate(
        alp_solve,
        None,
        lambda t, w, alp: (jnp.sum((w[:, 0] - xT)**2),
                           jnp.column_stack([2*(w[:, 0] - xT), jnp.zeros_like(w[:, 1])]),
                           jnp.zeros_like(alp)),
        extra_cfg)
    
    print(ret_y[0][:, 0] - xT)
