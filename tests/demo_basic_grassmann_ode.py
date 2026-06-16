from functools import partial


import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import random, jvp, grad

from jmode.utils.utils import (grand, tdot, complement_basis_for_vector,
                                   tTdot, esqrtm, sym2)

from jmode.manifolds.basic_grassmann_ode import (
    Grassmann, ParametrizedGrassmannODEBasicTest)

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

    return jnp.sum(x*jnp.einsum('ij,jl->il', amatg, x), axis=(0, 1)) \
        + t*jnp.sum((alpm1.T@x@x.T@alpm1)**3), \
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

    return jnp.sum((x@x.T)*jnp.einsum('ij,jl->il', amatg, x@x.T) + t*jnp.sum((alpm1.T@x@x.T@alpm1)**3), axis=(0, 1)), \
        jnp.sum(dx*jnp.einsum('ij,jl->il', amatg+amatg.T, x), axis=(0, 1)) \
        + t*6*jnp.sum((alpm1.T@x@x.T@alpm1)**2*(alpm1.T@dx@x.T@alpm1)),\
        6*t*jnp.sum((alpm1.T@x@x.T@alpm1)**2*(alpm1.T@x@x.T@dalpm1), axis=(0, 1))



def test_gradient(key, GrassODE, alp):
    mgr = GrassODE.man
    n, p = mgr.shape
    amat, key = grand(key, (n, n))
    amatg, key = grand(key, (n, n))
    
    aret = GrassODE._split_alpha(alp)
    qq, key = grand(key, (p, p))
    qq, _ = jla.qr(qq)
    x, key = mgr.rand_point(key)
    t = .5
    dalp, key = grand(key, alp.shape)
    xi, key = mgr.rand_vec(key, x)
    
    ret = jax_FG2(t, x, alp, amat)
    print(cz(ret[1] - jax.grad(lambda x: jax_FG2(t, x, alp, amat)[0])(x)))

    ret3 = jax_FG3(t, x, alp, amat)
    print(cz(ret3[1] - jax.grad(lambda x: jax_FG3(t, x, alp, amat)[0])(x)))

    ret3a = jax_FG3(t, x, alp, amat)
    print(cz(ret3a[2] - jax.grad(lambda alp: jax_FG3(t, x, alp, amat)[0])(alp)))

    ret3b = dFG3(t, x, alp, xi, dalp, amat)
    print(ret3b[1] - jax.jvp(lambda x: jax_FG3(t, x, alp, amat)[0], (x,), (xi,))[1])
    print(ret3b[2] - jax.jvp(lambda alp: jax_FG3(t, x, alp, amat)[0], (alp,), (dalp,))[1])
    

    ret4 = jax_gG3(t, x, alp, amatg)
    ret4b = dgG3(t, x, alp, xi, dalp, amatg)

    print(ret4b[1] - jax.jvp(lambda x: jax_gG3(t, x, alp, amatg)[0], (x,), (xi,))[1])
    print(ret4b[2] - jax.jvp(lambda alp: jax_gG3(t, x, alp, amatg)[0], (alp,), (dalp,))[1])
    print(cz(ret4[2] - jax.grad(lambda alp: jax_gG3(t, x, alp, amatg)[0])(alp)))


    

def testGrassmann():
    n = 5
    p = 3
    key = random.PRNGKey(0)

    mgr = Grassmann(n, p)

    x, key = mgr.rand_point(key)
    dw, key = grand(key, (n, p))
    dw2, key = grand(key, (n, p))
    xi = mgr.aff_proj(x, dw)

    qq, key = grand(key, (p, p))
    qq, _ = jla.qr(qq)
    
    ret2 = mgr.d_approx_nearest(dw, dw2)
    
    print(cz(jax.jvp(mgr.approx_nearest, (dw,), (dw2,))[1]
             - ret2[1]))

    gr_ode = ParametrizedGrassmannODEBasicTest(
        mgr, static_pars=jnp.array([.1, .2]))
    
    t = .1
    a_drift_0, key = grand(key, (2*n-1,))
    a_drift_1, key = grand(key, (2*n-1,))
    a_drift_0 = jnp.abs(a_drift_0)
    a_drift_1 = jnp.abs(a_drift_1)    
    a_x, key = grand(key, (n, p))
    alp = jnp.abs(jnp.concatenate([a_drift_0, a_drift_1, a_x.reshape(-1)]))
    dalp, key = grand(key, alp.shape)

    aret = gr_ode._split_alpha(alp)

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

    xi0, key = gr_ode.man.rand_vec(key, gr_ode.x_base_0)
    eta0, key = gr_ode.man.rand_vec(key, gr_ode.x_base_0)

    def test_gamma(self, x0, xi0, eta0):
        v1 = jax.jvp(lambda x: self.inner(t, x, None, xi0, xi0),
                     (x0,), (eta0,))[1]
        print(v1)
        print(self.inner(t, x, None, xi0, self.bt(t)*xi0))
        print(jnp.sum(xi0*xi0))

    test_gamma(gr_ode, gr_ode.x_base_0, xi0, eta0)

    vf = gr_ode.vector_field(t, x, alp)
    print(cz(x.T@vf))

    print(cz(gr_ode.dxa_vector_field(t, x, alp, xi, dalp)[0] - vf))
    print(cz(gr_ode.dxa_vector_field(t, x, alp, xi, dalp)[1]
             - jax.jvp(lambda x: gr_ode.vector_field(t, x, alp), (x,), (xi,))[1]))

    print(cz(gr_ode.dxa_vector_field(t, x, alp, xi, dalp)[2]
             - jax.jvp(lambda alp: gr_ode.vector_field(t, x, alp), (alp,), (dalp,))[1]))

    dalp2 = grand(key, dalp.shape)
    print(jnp.sum(gr_ode.dxa_vector_field(t, x, alp, xi, dalp)[2]*dw))


    def x_proj_simple(self, x, omg, pp):
        return - pp@omg.T@x - omg@pp.T@x

    print(jnp.sum(gr_ode.man.x_aff_proj(x, dw, dw2)*xi))
    print(jnp.sum(gr_ode.man.d_aff_proj(x, xi, dw)*dw2))

    def _apply_alpha_T_dx_dev(self, t, omg, a_drift_0, a_drift_1, dx):
        n, p = self.man.shape
        return jnp.sum(((a_drift_0 + t*a_drift_1)[:n][:, None]*omg)*dx) \
            + jnp.sum(
                omg[:-1, :]*(
                    (a_drift_0 + t*a_drift_1)[n:][:, None]*dx[1:, :]))

    def _apply_alpha_T_dx(self, t, pp, a_drift_0, a_drift_1):
        n, p = self.man.shape
        return (a_drift_0 + t*a_drift_1)[:n][:, None]*pp \
            + jnp.zeros((n, p)).at[1:, :].set(
                pp[:-1, :]*((a_drift_0 + t*a_drift_1)[n:][:, None]))
    
    print(jnp.sum(gr_ode._apply_alpha_T_dx(t, dw, a_drift_0, a_drift_1)*xi))
    print(jnp.sum(gr_ode._apply_alpha(t, xi, a_drift_0, a_drift_1)*dw))
    print(jnp.sum(_apply_alpha_T_dx_dev(gr_ode, t, dw, a_drift_0, a_drift_1, xi)))

    def _apply_alpha_T_da_dev(self, t, x, omg, dalp):
        da_drift_0, da_drift_1, _ = self._split_alpha(dalp)
        n, p = self.man.shape
        
        ret = jnp.sum(da_drift_0[:n][:, None]*x*omg) \
            + jnp.sum(omg[:-1, :]*x[1:, :]*da_drift_0[n:][:, None]) \
            \
            + jnp.sum(t*da_drift_1[:n][:, None]*x*omg) \
            + jnp.sum(omg[:-1, :]*x[1:, :]*t*da_drift_1[n:][:, None])
        ret0 = jnp.concatenate([
            jnp.sum(x*omg, axis=1),
            jnp.sum(omg[:-1, :]*x[1:, :], axis=1)])
            
        ret1 = jnp.concatenate([
            t*jnp.sum(x*omg, axis=1),
            t*jnp.sum(omg[:-1, :]*x[1:, :], axis=1)])
        return ret0.dot(da_drift_0) + ret1.dot(da_drift_1)

    def _apply_alpha_T_da(self, t, x, pp):
        n, p = self.man.shape
        ret0 = jnp.concatenate([
            jnp.sum(x*pp, axis=1),
            jnp.sum(pp[:-1, :]*x[1:, :], axis=1)])
        ret1 = jnp.concatenate([
            t*jnp.sum(x*pp, axis=1),
            t*jnp.sum(pp[:-1, :]*x[1:, :], axis=1)])
            
        return jnp.concatenate([ret0, ret1, jnp.zeros(n*p)])

    print(_apply_alpha_T_da_dev(gr_ode, t, xi, dw, dalp))
    print(jnp.sum(gr_ode._apply_alpha(t, xi, dalp[:2*n-1], dalp[2*n-1:4*n-2])*dw))
    
    print(gr_ode._apply_alpha_T_da(t, xi, dw).dot(dalp))
    

    def dxa_vector_field_adjoint_dev(self, t, x, alp, dx, dalp, pp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        da_drift_0, da_drift_1, da_x = self._split_alpha(dalp)
        # (a_drift_0 + t*a_drift_1)[:, None]*x
        val = self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        vvfx = jnp.sum(self.man.x_aff_proj(x, pp, self._apply_alpha(t, x, a_drift_0, a_drift_1))*dx) \
            + jnp.sum(self._apply_alpha_T_dx(t, self.man.aff_proj(x, pp), a_drift_0, a_drift_1)*dx)

        vvfa = jnp.sum(self._apply_alpha_T_da(t, x, self.man.aff_proj_T(x, pp))*dalp)

        return vvfx, vvfa
        
    ret = dxa_vector_field_adjoint_dev(gr_ode, t, x, alp, xi, dalp, dw)
    print(ret[0] - jnp.sum(gr_ode.dxa_vector_field(t, x, alp, xi, dalp)[1]*dw))
    print(ret[1] - jnp.sum(gr_ode.dxa_vector_field(t, x, alp, xi, dalp)[2]*dw))

    def dxa_vector_field_adjoint(self, t, x, alp, pp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        val = self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        gradx = self.man.x_aff_proj(x, pp, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
            + self._apply_alpha_T_dx(t, self.man.aff_proj(x, pp), a_drift_0, a_drift_1)

        grada = self._apply_alpha_T_da(t, x, self.man.aff_proj_T(x, pp))

        return val, self.man.aff_proj(x, gradx), grada
        
    ret = gr_ode.dxa_vector_field_adjoint(t, x, alp, dw)
    print(jnp.sum(ret[1]*xi) - jnp.sum(gr_ode.dxa_vector_field(t, x, alp, xi, dalp)[1]*dw))
    print(jnp.sum(ret[2]*dalp) - jnp.sum(gr_ode.dxa_vector_field(t, x, alp, xi, dalp)[2]*dw))
    
    amat, key = grand(key, (n, n))


    t_final = .2
    n_path = 10000*2
    # n_div = 1000*3
    n_div = 50
    d_coeff = .5

    params = alp, t_final, n_div

    # test
    print(gr_ode.x_0(alp))

    # t = .1

    # simulate with derivatives
    dlt = 1e-4
    n_div1 = 2
    parmtest = t_final, n_div1

    ret2a = gr_ode.path_simulate(
        alp, dalp, None,
        lambda x, alp, dx, dalp: dFG3(t_final, x, alp, dx, dalp, amat),
        (t_final, n_div))

    ret2a1 = gr_ode.path_simulate(
        alp+dlt*dalp, dalp, None,
        lambda x, alp, dx, dalp: dFG3(t_final, x, alp, dx, dalp, amat),
        (t_final, n_div))

    print((ret2a1[1] - ret2a[1])/dlt)

    ret2b = jax.jvp(lambda alp:
                    gr_ode.path_simulate(
                        alp, dalp, None,
                        lambda x, alp, dx, dalp: dFG3(t_final, x, alp, dx, dalp, amat),
                        (t_final, n_div))[1],
                    (alp,), (dalp,)
                    )

    

    print(ret2b)
    print(ret2a[-1])
    n_inner = 10
    t0 = 0

    val = gr_ode.integrate(
        alp, None,
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    print(jax.jvp(lambda alp:
                  gr_ode.integrate(
                      alp, None,
                      lambda t, x, alp: jax_FG3(t, x, alp, amat),
                      (t0, t_final, n_div, n_inner))[1],
                  (alp,), (dalp,))[1])
    

    retadj = gr_ode.adjoint_gradient(
        alp,
        None,
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    print(retadj[-1])
    print(retadj[-1].dot(dalp))


    def compare_steps(self, x, t, alp, h, n_inner, n_steps):
        y0 = x.copy()
        y = x.copy()
        yeu = x.copy()
        mu = jnp.zeros((p, p))
        
        ymusave = []
        yeusave = []
        for i in range(n_steps):
            for _ in range(n_inner):
                diff = y - 0.5*y@mu \
                    - y0 - 0.5*h*(self.vector_field(t+h/2, y0, alp)
                                  + self.vector_field(t+h/2, y, alp))
                diff1 = y.T@y - jnp.eye(p)
                # print(i, jnp.sqrt(jnp.sum(diff**2) + jnp.sum(diff1**2)))
                dmu = y.T@diff - diff1
                dy = - diff + y@dmu
                y += dy
                mu += dmu
                
            yeu = self.man.retract(yeu, h*self.vector_field(t, yeu, alp))
            yeusave.append(yeu)
            # print(i, jnp.sqrt(jnp.sum(diff**2) + jnp.sum(diff1**2)))
            
            ymusave.append([y, mu])
            y0 = y.copy()
            t += h
        return ymusave, yeusave, t

    print(jnp.sum(gr_ode.da_x_0(alp, dalp)[1]*xi))
    print(jnp.sum(gr_ode.da_x_0_T(alp, xi)*dalp))

    
    t0 = 0.

    # 
    h = t_final/n_div
    ret_steps = compare_steps(gr_ode, gr_ode.x_0(alp), t0, alp, h, n_inner, n_div)

    retx = gr_ode.path_simulate(
        alp, dalp,
        None,
        lambda x, alp, dx, dalp: dFG3(t_final, x, alp, dx, dalp, amat),
        (t_final, n_div))
    
    
    ret = gr_ode.adjoint_gradient(
        alp, None,
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    print(retx[-1])
    print(ret[-1].dot(dalp))
    
    # with path
    retx = gr_ode.path_simulate(
        alp, dalp,
        None,
        lambda x, alp, dx, dalp: dFG3(t_final, x, alp, dx, dalp, amat),
        (t_final, n_div))

    
    retxg = gr_ode.path_simulate(
        alp, dalp,
        lambda t, x, alp, dx, dalp: dgG3(t, x, alp, dx, dalp, amat),        
        lambda x, alp, dx, dalp: dFG3(t_final, x, alp, dx, dalp, amat),
        (t_final, n_div))

    ret3 = gr_ode.adjoint_gradient(
            alp,
            lambda t, x, alp: jax_gG3(t, x, alp, amat),            
            lambda t, x, alp: jax_FG3(t, x, alp, amat),
            (t0, t_final, n_div, n_inner))

    print(retxg[-1])
    print(ret3[-1].dot(dalp))


    def df_step_eq(self, y0, ymu, t, alp, h, n_inner, dymu):
        """ This is S1, derivative in ymu. True value y of forward_step is given
        """
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]
        dalp = jnp.zeros_like(alp)
        
        vf, dvfx, _ = self.dxa_vector_field(t+h/2, y, alp, dy, dalp)
        diff = y - y@mu \
            - y0 - 0.5*h*(self.vector_field(t+h/2, y0, alp) + vf)
        diff1 = y.T@y - jnp.eye(p)

        d_diff = dy - dy@mu - y@dmu - 0.5*h*(dvfx)
        d_diff1 = sym2(y.T@dy)
        
        return jnp.concatenate([diff, diff1], axis=0), \
            jnp.concatenate([d_diff, d_diff1], axis=0)

    y0 = gr_ode.x_0(alp)
    mu0, key = grand(key, (p, p))
    ymu = jnp.concatenate([y0, mu0], axis=0)
    dymu, key = grand(key, (n+p, p))
    # dymu = dymu.at[n:, :].set(sym2(dymu[n:, :]))

    dymu2, key = grand(key, (n+p, p))
    # dymu2 = dymu2.at[n:, :].set(sym2(dymu2[n:, :]))
    

    print(jax.jvp(lambda ymu: df_step_eq(gr_ode, y0, ymu, t0, alp, h, n_inner, dymu)[0],
                  (ymu,), (dymu,))[1])
    print(df_step_eq(gr_ode, y0, ymu, t0, alp, h, n_inner, dymu)[1])


    rhs = jax.jvp(lambda ymu: df_step_eq(gr_ode, y0, ymu, t0, alp, h, n_inner, dymu)[0],
                  (ymu,), (dymu,))[1]

    print(rhs - df_step_eq(gr_ode, y0, ymu, t0, alp, h, n_inner, dymu)[1])

    def K(self, y0, ymu, dymu):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        # dmu = dymu[n:, :]

        # rm =  -sym2(y.T@dymu[:n, :]) + dymu[n:, :]
        # ry = dymu[:n, :] + y@rm
        ry = dymu[:n, :] - y@dymu[n:, :]
        rm = y.T@dy
        return jnp.concatenate([ry, rm], axis=0)

    def KT(self, y0, ymu, dymu):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]

        # rm =  -sym2(y.T@dymu[:n, :]) + dymu[n:, :]
        # ry = dymu[:n, :] + y@rm
        ry = dymu[:n, :] + y@dymu[n:, :]
        rm = -y.T@dy
        return jnp.concatenate([ry, rm], axis=0)
    
    print(jnp.sum(K(gr_ode, y0, ymu, dymu)*dymu2))
    print(jnp.sum(KT(gr_ode, y0, ymu, dymu2)*dymu))
    
    def Kinv(self, y0, ymu, dymu):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]

        ry = dymu[:n, :] - y@y.T@dymu[:n, :] + y@dymu[n:, :]
        rm =  -y.T@dymu[:n, :] + dymu[n:, :]
        return jnp.concatenate([ry, rm], axis=0)

    print(cz(Kinv(gr_ode, y0, ymu, K(gr_ode, y0, ymu, dymu)) - dymu))

    @partial(jax.jit, static_argnums=(0,))
    def KinvT(self, y0, ymu, dymu):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]
        ry = - y@dymu[n:, :] + dymu[:n, :] - y@(y.T@dymu[:n, :])
        rm = dymu[n:, :] + y.T@dymu[:n, :]
        
        return jnp.concatenate([ry, rm], axis=0)

    print(jnp.sum(Kinv(gr_ode, y0, ymu, dymu)*dymu2))
    print(jnp.sum(KinvT(gr_ode, y0, ymu, dymu2)*dymu))

    def df_mid_step_eq(self, y0, ymu, t, alp, h, n_inner, rymu):
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dalp = jnp.zeros_like(alp)
        ry = rymu[:n, :]
        rmu = rymu[n:, :]

        vf, dvfx, dvfa = self.dxa_vector_field(t+h/2, y, alp, ry, dalp)
        # lhs1 = rmu + sym2((0.5*y.T@ry@mu + 0.5*h*y.T@dvfx))
        # lhs0 = ry - 0.5*ry@mu - 0.5*y@rmu - 0.5*h*dvfx + 0.5*y@lhs1
        lhs1 = rmu + y.T@(ry@mu + 0.5*h*dvfx)
        lhs0 = ry + y@lhs1
        
        return jnp.concatenate([lhs0, lhs1], axis=0)

    diff = df_step_eq(gr_ode, y0, ymu, t, alp, h, n_inner, dymu)[1] \
        - K(gr_ode, y0, ymu, df_mid_step_eq(gr_ode, y0, ymu, t, alp, h, n_inner, dymu))
    print(diff)
    
    
    @partial(jax.jit, static_argnums=(0,))
    def dxa_vector_field_raw_adjoint(self, t, x, alp, pp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        val = self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        return self.man.x_aff_proj(x, pp, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
            + self._apply_alpha_T_dx(t, self.man.aff_proj(x, pp), a_drift_0, a_drift_1)


    

    @partial(jax.jit, static_argnums=(0,))
    def solve_df_mid_step_eq_adjoint(self, y0, ymu, t, alp, h, n_inner, rhs2):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        ry2 = rhs2[:n, :]
        rmu2 = rhs2[n:, :]

        dy2 = rhs2[:n, :]
        dmu2 = rhs2[n:, :]

        def cond_fn(carry):
            _, _, i = carry
            return i < n_inner

        def body_fn(carry):
            dy2, dmu2, i = carry
            dmu2 = rmu2 + 0.5 * sym(y.T @ dy2) - 0.5 * sym(y.T @ dy2)
            dy2 = (ry2
                   - y @ dmu2.T @ mu.T
                   + 0.5 * dy2 @ mu.T
                   - 0.5 * y @ sym(y.T @ dy2) @ mu.T
                   - h * self.dxa_vector_field_raw_adjoint(
                       t + h / 2, y, alp, y @ dmu2 + 0.5 * y @ sym(y.T @ dy2) - 0.5 * dy2))
            return dy2, dmu2, i + 1

        dy2, dmu2, _ = jax.lax.while_loop(cond_fn, body_fn, (dy2, dmu2, 0))

        return jnp.concatenate([dy2, dmu2], axis=0)
    

    @partial(jax.jit, static_argnums=(0,))
    def solve_S1(self, y0, y, mu, tf, alp, h, n_inner, ai):
        """ 
        """
        p = y0.shape[1]
        ymu = jnp.concatenate([y, mu], axis=0)
        aiz = jnp.concatenate([ai, jnp.zeros((p, p))], axis=0)
        return self.KinvT(
            y0, ymu,
            self.solve_df_mid_step_eq_adjoint(y0, ymu, tf-h, alp, h, n_inner, aiz))[:-p, :]

    
    
    @partial(jax.jit, static_argnums=(0,))
    def forward_step(self, y0, y, mu, t, alp, h, n_iters):
        def body_fn(_, carry):
            y, mu = carry
            diff = (y - y @ mu
                    - y0
                    - 0.5 * h * (self.vector_field(t + h / 2, y0, alp)
                                 + self.vector_field(t + h / 2, y, alp)))
            diff1 = y.T @ y - jnp.eye(y.shape[1])
            dmu = y.T @ diff - diff1
            dy  = -diff + y @ dmu
            return y + dy, mu + dmu

        y, mu = jax.lax.fori_loop(0, n_iters, body_fn, (y, mu))
        return y, mu

    @partial(jax.jit, static_argnums=(0,))    
    def backward_step(self, y0, y, mu, tf, alp, h, n_iters):
        def body_fn(_, carry):
            y0, mu = carry
            diff = (y0 + 0.5 * h * (self.vector_field(tf - h / 2, y0, alp)
                                    + self.vector_field(tf - h / 2, y, alp))
                    - y + y @ mu)
            diff1 = y0.T @ y0 - jnp.eye(y0.shape[1])
            dmu = -y0.T @ diff + diff1
            dy0 = -diff - y0 @ dmu
            return y0 + dy0, mu + dmu

        y0, mu = jax.lax.fori_loop(0, n_iters, body_fn, (y0, mu))
        return y0, mu


def bad():
    # @partial(jax.jit, static_argnums=(0,))
    def forward_step(self, y0, y, mu, t, alp, h, n_iters):
        def body_fn(_, carry):
            y, mu = carry
            diff = (y - y @ mu
                    - y0
                    - 0.5 * h * (self.vector_field(t + h / 2, y0, alp)
                                 + self.vector_field(t + h / 2, y, alp)))
            diff1 = y.T @ y - jnp.eye(y.shape[1])
            dmu = y.T @ diff - diff1
            dy  = -diff + y @ dmu
            return y + dy, mu + dmu

        y, mu = jax.lax.fori_loop(0, n_iters, body_fn, (y, mu))
        return y, mu

    # @partial(jax.jit, static_argnums=(0,))    
    def backward_step(self, y0, y, mu, tf, alp, h, n_iters):
        def body_fn(_, carry):
            y0, mu = carry
            diff = (y0 + 0.5 * h * (self.vector_field(tf - h / 2, y0, alp)
                                    + self.vector_field(tf - h / 2, y, alp))
                    - y + y @ mu)
            diff1 = y0.T @ y0 - jnp.eye(y0.shape[1])
            dmu = -y0.T @ diff + diff1
            dy0 = -diff - y0 @ dmu
            return y0 + dy0, mu + dmu

        y0, mu = jax.lax.fori_loop(0, n_iters, body_fn, (y0, mu))
        return y0, mu

    # ymu0 = jnp.concatenate([x.reshape(-1), jnp.zeros((p*(p+1))//2)])
    t0 = 0
    h = t_final/n_div
    
    ysolve, musolve = gr_ode.forward_step(x, x.copy(), jnp.zeros((p, p)), t0, alp, h, 10)
    x0, musolve_0 = gr_ode.backward_step(ysolve.copy(), ysolve, jnp.zeros((p, p)), t0+h, alp, h, 10)

    print(cz(x0 - x))

    # check:
    print((ysolve - x)/h)
    print(gr_ode.vector_field(t0, x, alp))
    
    
