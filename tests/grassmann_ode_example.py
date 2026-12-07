import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import jvp, grad

# from jmode.utils.utils import (grand, tdot, complement_basis_for_vector,
#                                   tTdot, esqrtm, sym2)

from jmode.utils.random import RandomKey

from jmode.manifolds.grassmann import Grassmann
from jmode.core.mid_point import ImplicitMidPoint


from jmode.models.demo_grassmann_ode import (
    ParametrizedGrassmannODEDemo)

jax.config.update("jax_enable_x64", True)


def cz(a):
    return jnp.max(jnp.abs(a))


def jax_FG2(t, x, alp, amat):
    return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x), axis=(0, 1)) + jnp.sum((x@x.T)**3), \
        jnp.einsum('ij,jl->il', amat+amat.T, x) + 6*(x@x.T)**2@x, jnp.zeros_like(alp)


@jax.jit
def jax_FG3(t, x, alp, amat):
    n_p = x.reshape(-1).shape[0]
    alpm = alp[:n_p].reshape(x.shape)
    return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x), axis=(0, 1))  + jnp.sum((alpm.T@x@x.T@alpm)**3), \
        jnp.einsum('ij,jl->il', amat+amat.T, x) + 6*alpm@(alpm.T@x@x.T@alpm)**2@alpm.T@x, \
        jnp.zeros_like(alp).at[:n_p].set((6*x@x.T@alpm@(alpm.T@x@x.T@alpm)**2).reshape(-1))


@jax.jit
def jax_gG3(t, x, alp, amatg):
    n_p = x.reshape(-1).shape[0]
    alpm1 = alp[1:n_p+1].reshape(x.shape)

    return jnp.sum(x * (amatg @ x)) + t * jnp.sum((alpm1.T @ x @ x.T @ alpm1)**3), \
        jnp.einsum('ij,jl->il', amatg+amatg.T, x) + 6*t*alpm1@(alpm1.T@x@x.T@alpm1)**2@alpm1.T@x, \
        jnp.zeros_like(alp).at[1:n_p+1].set((t*(6*x@x.T@alpm1@(alpm1.T@x@x.T@alpm1)**2)).reshape(-1))


@jax.jit
def dFG3(t, x, alp, dx, dalp, amat):
    n_p = x.reshape(-1).shape[0]
    alpm = alp[:n_p].reshape(x.shape)
    dalpm = dalp[:n_p].reshape(x.shape)

    return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x), axis=(0, 1))  + jnp.sum((alpm.T@x@x.T@alpm)**3), \
        jnp.sum(dx*jnp.einsum('ij,jl->il', amat+amat.T, x), axis=(0, 1)) \
        + 6*jnp.sum((alpm.T@x@x.T@alpm)**2*(alpm.T@dx@x.T@alpm)),\
        6*jnp.sum((alpm.T@x@x.T@alpm)**2*(alpm.T@x@x.T@dalpm), axis=(0, 1))


@jax.jit
def dgG3(t, x, alp, dx, dalp, amatg):
    n_p = x.reshape(-1).shape[0]
    alpm1 = alp[1:n_p+1].reshape(x.shape)
    dalpm1 = dalp[1:n_p+1].reshape(x.shape)

    return jnp.sum(x * (amatg @ x)) + t * jnp.sum((alpm1.T @ x @ x.T @ alpm1)**3), \
        jnp.sum(dx*jnp.einsum('ij,jl->il', amatg+amatg.T, x), axis=(0, 1)) \
        + t*6*jnp.sum((alpm1.T@x@x.T@alpm1)**2*(alpm1.T@dx@x.T@alpm1)),\
        6*t*jnp.sum((alpm1.T@x@x.T@alpm1)**2*(alpm1.T@x@x.T@dalpm1), axis=(0, 1))


def test_gradient(key, gr_ode, alp):
    mgr = gr_ode.man
    n, p = mgr.shape

    amat = key.randn((n, n))
    amatg = key.randn((n, n))
    
    print(gr_ode._split_alpha(alp))
    qq = key.randn((p, p))
    qq, _ = jla.qr(qq)
    x = mgr.rand_point(key)
    t = .5
    dalp = key.randn(alp.shape)
    xi = mgr.rand_hvec(key, x)
    
    ret = jax_FG2(t, x, alp, amat)
    print(cz(ret[1] - jax.grad(lambda x: jax_FG2(t, x, alp, amat)[0])(x)))

    ret3 = jax_FG3(t, x, alp, amat)
    print(cz(ret3[1] - jax.grad(lambda x: jax_FG3(t, x, alp, amat)[0])(x)))

    ret3a = jax_FG3(t, x, alp, amat)
    print(cz(ret3a[2] - jax.grad(lambda alp: jax_FG3(t, x, alp, amat)[0])(alp)))

    ret3b = dFG3(t, x, alp, xi, dalp, amat)
    print(ret3b[1] - jvp(lambda x: jax_FG3(t, x, alp, amat)[0], (x,), (xi,))[1])
    print(ret3b[2] - jvp(lambda alp: jax_FG3(t, x, alp, amat)[0], (alp,), (dalp,))[1])
    
    ret4 = jax_gG3(t, x, alp, amatg)
    ret4b = dgG3(t, x, alp, xi, dalp, amatg)

    print(ret4b[1] - jvp(lambda x: jax_gG3(t, x, alp, amatg)[0], (x,), (xi,))[1])
    print(ret4b[2] - jvp(lambda alp: jax_gG3(t, x, alp, amatg)[0], (alp,), (dalp,))[1])
    print(cz(ret4[2] - grad(lambda alp: jax_gG3(t, x, alp, amatg)[0])(alp)))
    

def testGrassmann():
    n = 5
    p = 3
    key = RandomKey(0)

    mgr = Grassmann((n, p))

    x = mgr.rand_point(key)
    dw = key.randn((n, p))
    dw2 = key.randn((n, p))
    xi = mgr.hproj(x, dw)

    print(mgr.d_approx_nearest(dw, xi)[1]
          - jax.jvp(lambda q: mgr.approx_nearest(q), (dw,), (xi,))[1])
    print(jnp.sum(mgr.d_approx_nearest(dw, xi)[1]*dw2))
    print(jnp.sum(mgr.d_approx_nearest_T(dw, dw2)*xi))

    qq = key.randn((p, p))
    qq, _ = jla.qr(qq)
    
    gr_ode = ParametrizedGrassmannODEDemo(
        mgr, ImplicitMidPoint, static_pars=jnp.array([.1, .2]))
    
    t = .1
    a_drift_0 = key.randn((2*n-1,))
    a_drift_1 = key.randn((2*n-1,))
    a_drift_0 = jnp.abs(a_drift_0)
    a_drift_1 = jnp.abs(a_drift_1)    
    a_x = key.randn((n, p))
    alp = jnp.abs(jnp.concatenate([a_drift_0, a_drift_1, a_x.reshape(-1)]))
    dalp = key.randn(alp.shape)

    print(gr_ode._split_alpha(alp))
    test_gradient(key, gr_ode, alp)    

    def _apply_alpha(self, t, x, a_drift_0, a_drift_1):
        n, p = self.man.shape
        ret = (a_drift_0 + t*a_drift_1)[:n][:, None]*x
        return ret + jnp.zeros((n, p)).at[:-1, :].set(
            (a_drift_0 + t*a_drift_1)[n:][:, None]*x[1:, :])
    
    xalp = _apply_alpha(gr_ode, t, x, a_drift_0, a_drift_1)

    print(cz(x.T@gr_ode.vector_field(t, x, alp)))

    print(cz(gr_ode.vector_field(t, x, alp)@qq - gr_ode.vector_field(t, x@qq, alp)))

    val1 = jax.jvp(lambda x: gr_ode.vector_field(t, x, alp), (x,), (xi,))[1]
    val1a = gr_ode.dxa_vector_field(t, x, alp, xi, dalp)[1]
    print(cz(val1 - val1a))

    val2 = jax.jvp(lambda alp: gr_ode.vector_field(t, x, alp), (alp,), (dalp,))[1]
    val2a = gr_ode.dxa_vector_field(t, x, alp, jnp.zeros_like(xi), dalp)[2]
    print(cz(val2 - val2a))
    
    xx0 = gr_ode.x_0(alp)
    print(cz(xx0.T@xx0 - jnp.eye(p)))

    vf = gr_ode.vector_field(t, x, alp)
    print(cz(x.T@vf))

    print(cz(gr_ode.dxa_vector_field(t, x, alp, xi, dalp)[0] - vf))
    print(cz(gr_ode.dxa_vector_field(t, x, alp, xi, dalp)[1]
             - jax.jvp(lambda x: gr_ode.vector_field(t, x, alp), (x,), (xi,))[1]))

    print(cz(gr_ode.dxa_vector_field(t, x, alp, xi, dalp)[2]
             - jax.jvp(lambda alp: gr_ode.vector_field(t, x, alp), (alp,), (dalp,))[1]))

    print(jnp.sum(gr_ode.dxa_vector_field(t, x, alp, xi, dalp)[2]*dw))

    print(jnp.sum(gr_ode.man.x_hproj(x, dw, dw2)*xi))
    print(jnp.sum(gr_ode.man.d_hproj(x, xi, dw)*dw2))

    print(jnp.sum(gr_ode._apply_alpha_T_dx(t, dw, a_drift_0, a_drift_1)*xi))
    print(jnp.sum(gr_ode._apply_alpha(t, xi, a_drift_0, a_drift_1)*dw))

    print(jnp.sum(gr_ode._apply_alpha(t, xi, dalp[:2*n-1], dalp[2*n-1:4*n-2])*dw))
    print(gr_ode._apply_alpha_T_da(t, xi, dw).dot(dalp))
    
    ret = gr_ode.da_vector_field_adj(t, x, alp, dw)
    print(jnp.sum(ret*dalp) - jnp.sum(gr_ode.dxa_vector_field(t, x, alp, xi, dalp)[2]*dw))
    
    n_inner = 10
    t0 = 0
    t_final = 1.
    n_div = 50
    ts = t0 + (t_final-t0)/n_div*jnp.arange(n_div+1)
    amat = key.randn((n, n))

    val = gr_ode.integrate(
        alp, None,
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        ts, n_inner)

    print(jax.jvp(lambda alp:
                  gr_ode.integrate(
                      alp, None,
                      lambda t, x, alp: jax_FG3(t, x, alp, amat),
                      ts, n_inner)[1],
                  (alp,), (dalp,))[1])

    retadj = gr_ode.adjoint_gradient(
        alp,
        None,
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        ts, n_inner)

    print(retadj[-1])
    print(retadj[-1].dot(dalp))

    print(jnp.sum(gr_ode.da_x_0(alp, dalp)[1]*xi))
    print(jnp.sum(gr_ode.da_x_0_T(alp, xi)*dalp))


if __name__ == '__main__':
    testGrassmann()
    
