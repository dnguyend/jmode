from functools import partial


import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import random, jvp, grad

from malliavin.utils.utils import (grand, tdot, complement_basis_for_vector,
                                   tTdot, esqrtm)

from malliavin.manifolds.basic_unconstrained_ode import (
    FullMatrix, ParametrizedFullMatrixODEBasic)

jax.config.update("jax_enable_x64", True)


def cz(a):
    return jnp.max(jnp.abs(a))


def testFullMatrix():
    n = 3
    p = 2
    key = random.PRNGKey(0)

    fm = FullMatrix(n, p)

    x, key = fm.rand_point(key)
    dw, key = grand(key, (n, p))
    dw2, key = grand(key, (n, p))
    xi = fm.aff_proj(x, dw)

    ret2 = fm.d_approx_nearest(dw, dw2)
    
    print(cz(jax.jvp(lambda q: fm.approx_nearest(q), (dw,), (dw2,))[1]
             - ret2[1]))

    FMODE = ParametrizedFullMatrixODEBasic(
        fm, static_pars=jnp.array([.1, .2]))
    t = .1
    a_drift_0, key = grand(key, (2*n*p-1,))
    a_drift_1, key = grand(key, (2*n*p-1,))
    a_x, key = grand(key, (n, p))
    alp = jnp.abs(jnp.concatenate([a_drift_0, a_drift_1, a_x.reshape(-1)]))
    dalp, key = grand(key, alp.shape)

    a_drift_0, a_drift_1, a_x = FMODE._split_alpha(alp)

    def _apply_alpha(self, t, x, a_drift_0, a_drift_1):
        n, p = self.man.shape
        ret = (a_drift_0 + t*a_drift_1)[:n*p].reshape(n, p)*x
        return ret + jnp.zeros(n*p).at[:-1].set(
            (a_drift_0 + t*a_drift_1)[n*p:]*x.reshape(-1)[1:]).reshape(n, p)
    
    xalp = _apply_alpha(FMODE, t, x, a_drift_0, a_drift_1)

    def _mapply_alpha2(self, t, x, a_drift_0, a_drift_1):
        n, p = self.man.shape
        mat = jnp.diag((a_drift_0 + t*a_drift_1)[:n*p])
        mat = mat.at[jnp.arange(0, n*p-1), jnp.arange(1, n*p)].set((a_drift_0 + t*a_drift_1)[n*p:])
        # return ret + jnp.zeros(n*p).at[:-1].set(            *x.reshape(-1)[1:]).reshape(n, p)
        return mat

    mm = _mapply_alpha2(FMODE, t, x, a_drift_0, a_drift_1)
    print(mm@x.reshape(-1) - FMODE.vector_field(t, x, alp).reshape(-1))
    
    val1 = jax.jvp(lambda x: FMODE.vector_field(t, x, alp), (x,), (xi,))[1]
    val1a = FMODE.dxa_vector_field(t, x, alp, xi, dalp)[1]
    print(cz(val1 - val1a))

    val2 = jax.jvp(lambda alp: FMODE.vector_field(t, x, alp), (alp,), (dalp,))[1]
    val2a = FMODE.dxa_vector_field(t, x, alp, jnp.zeros_like(xi), dalp)[2]
    print(cz(val2 - val2a))
    
    _ = FMODE.x_0(alp)

    xi0, key = FMODE.man.rand_vec(key, FMODE.x_base_0)
    eta0, key = FMODE.man.rand_vec(key, FMODE.x_base_0)

    def test_gamma(self, x0, xi0, eta0):
        v1 = jax.jvp(lambda x: self.inner(t, x, None, xi0, xi0),
                     (x0,), (eta0,))[1]
        print(v1)
        print(self.inner(t, x, None, xi0, self.bt(t)*xi0))
        print(jnp.sum(xi0*xi0))

    test_gamma(FMODE, FMODE.x_base_0, xi0, eta0)

    vf = FMODE.vector_field(t, x, alp)

    print(cz(FMODE.dxa_vector_field(t, x, alp, xi, dalp)[0] - vf))
    print(cz(FMODE.dxa_vector_field(t, x, alp, xi, dalp)[1]
             - jax.jvp(lambda x: FMODE.vector_field(t, x, alp), (x,), (xi,))[1]))

    print(cz(FMODE.dxa_vector_field(t, x, alp, xi, dalp)[2]
             - jax.jvp(lambda alp: FMODE.vector_field(t, x, alp), (alp,), (dalp,))[1]))

    dalp2 = grand(key, dalp.shape)
    print(jnp.sum(FMODE.dxa_vector_field(t, x, alp, xi, dalp)[2]*dw))

    print(jnp.sum(FMODE.man.x_aff_proj(x, dw, dw2)*xi))
    print(jnp.sum(FMODE.man.d_aff_proj(x, xi, dw)*dw2))

    def _apply_alpha_T_dx_dev(self, t, omg, a_drift_0, a_drift_1, dx):
        n, p = self.man.shape
        return jnp.sum(((a_drift_0 + t*a_drift_1)[:n*p].reshape(n, p)*omg)*dx) \
            + jnp.sum(
                omg.reshape(-1)[:-1]*(
                    (a_drift_0 + t*a_drift_1)[n*p:]*dx.reshape(-1)[1:]))

    def _apply_alpha_T_dx(self, t, pp, a_drift_0, a_drift_1):
        n, p = self.man.shape
        return (a_drift_0 + t*a_drift_1)[:n*p].reshape(n, p)*pp \
            + jnp.zeros(n*p).at[1:].set(
                pp.reshape(-1)[:-1]*(
                    (a_drift_0 + t*a_drift_1)[n*p:])).reshape(n, p)
    
    print(jnp.sum(FMODE._apply_alpha_T_dx(t, dw, a_drift_0, a_drift_1)*xi))
    print(jnp.sum(FMODE._apply_alpha(t, xi, a_drift_0, a_drift_1)*dw))

    print(FMODE._apply_alpha_T_da(t, xi, dw).dot(dalp))
    print(jnp.sum(FMODE._apply_alpha(t, xi, dalp[:2*n*p-1], dalp[2*n*p-1:4*n*p-2])*dw))

    ret = FMODE.dxa_vector_field_adjoint(t, x, alp, dw)
    print(jnp.sum(ret[1]*xi) - jnp.sum(FMODE.dxa_vector_field(t, x, alp, xi, dalp)[1]*dw))
    print(jnp.sum(ret[2]*dalp) - jnp.sum(FMODE.dxa_vector_field(t, x, alp, xi, dalp)[2]*dw))

    def dxa_vector_field_adjoint(self, t, x, alp, pp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        val = self.man.proj_simple(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        gradx = self.man.x_proj_simple(x, pp, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
            + self._apply_alpha_T_dx(t, self.man.proj_simple(x, pp), a_drift_0, a_drift_1)

        grada = self._apply_alpha_T_da(t, x, self.man.proj_simple_T(x, pp))

        return val, self.man.proj_simple(x, gradx), grada
        
    ret = FMODE.dxa_vector_field_adjoint(t, x, alp, dw)
    print(jnp.sum(ret[1]*xi) - jnp.sum(FMODE.dxa_vector_field(t, x, alp, xi, dalp)[1]*dw))
    print(jnp.sum(ret[2]*dalp) - jnp.sum(FMODE.dxa_vector_field(t, x, alp, xi, dalp)[2]*dw))
    
    amat, key = grand(key, (n, n))

    def F(x):
        return jnp.sum(x*(amat@x) + x)

    @jax.jit
    def jax_F(x):
        """A is of size n, p, N and b is of size p, q, N
        return tdot(A, B) of size n, q, N
        """
        return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x) + x, axis=(0, 1))

    @jax.jit
    def jax_FG(x, dx):
        return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x) + x, axis=(0, 1)), \
            jnp.sum(dx*jnp.einsum('ij,jl->il', amat, x)
                    + x*jnp.einsum('ij,jl->il', amat, dx)
                    + dx,
                    axis=(0, 1))

    print(jax_FG(x, xi)[1] - jax.jvp(lambda x: jax_F(x), (x,), (xi,))[1])

    t_final = .2
    n_div = 1000

    params = alp, t_final, n_div

    # test
    print(FMODE.x_0(alp))

    # t = .1

    # simulate with derivatives
    dlt = 1e-4
    n_div1 = 2
    parmtest = t_final, n_div1

    ret2a = FMODE.path_simulate(alp, dalp, None, jax_FG, parmtest)
    
    ret2a1 = FMODE.path_simulate(alp+dlt*dalp, dalp, None, jax_FG, parmtest)
    print((ret2a1[1] - ret2a[1])/dlt)

    ret2b = jax.jvp(lambda alp:
                    FMODE.path_simulate(alp, dalp, None, jax_FG, parmtest)[1],
                    (alp,), (dalp,)
                    )

    print(ret2b)
    print(ret2a[-1])

    ret2 = FMODE.path_simulate(alp, dalp, None, jax_FG, params[1:])
    print(ret2[1].mean())
    print(ret2[-1].mean())
    ret2j = jax.jvp(lambda alp:
                    FMODE.path_simulate(alp, dalp, None, jax_FG, params[1:])[1],
                    (alp,), (dalp,)
                    )
    print(ret2j[1])

    # now, compute the gradient
    def jax_FG2(t, x, alp):
        return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x), axis=(0, 1)), \
            jnp.einsum('ij,jl->il', amat+amat.T, x), jnp.zeros_like(alp)

    def Hamiltonian(self, t, x, alp, p, fg_path_pay_off):
        return jnp.sum(p*self.vector_field(t, x, alp)) + fg_path_pay_off(t, x, alp)[0]

    def Hvectorfield(self, t, x, alp, p, fg_path_pay_off):
        # assume vector field is already tangent        
        vf, gvfx, gvfa = self.dxa_vector_field_adjoint(t, x, alp, p)
        f, gfx, gfa = fg_path_pay_off(t, x, alp)
        Hp = vf
        Hqx = gvfx + gfx
        Hqa = gvfa + gfa
        mHqx = self.man.d_proj_simple_T(x, vf, p) \
            - self.proj_simple_T(x, Hqx + self.x_proj_simple(x, vf, p))
        return Hp,  mHqx, Hqa


    def da_x_0_T(self, alp, dalp, b):
        _, _, a_x = self._split_alpha(alp)
        _, _, da_x = self._split_alpha(dalp)

        q = self.x_base_0 + a_x
        ei, ev = jla.eigh(q.T@q)
        x_i = ((q@ev)*(ei**(-.5))[None, :])@ev.T
        a = ((1/ei)[:, None]*((ev.T@(da_x.T@q + q.T@da_x)@ev)*(1/ei)[None, :]))/((1/ei**.5)[:, None] + (1/ei**.5)[None, :])
        ret = jnp.sum(b*(((da_x@ev)*(ei**(-.5))[None, :])@ev.T - ((q@ev)@a)@ev.T))
        print(ret)
        c = ((1/ei)[:, None]*((ev.T@(b.T@q + q.T@b)@ev)*(1/ei)[None, :]))/((1/ei**.5)[:, None] + (1/ei**.5)[None, :])
        
        ret = jnp.sum(da_x*(((b@ev)*(ei**(-.5))[None, :])@ev.T - ((q@ev)@c)@ev.T))
        
        
        print(ret)

    def da_x_0_T(self, alp, b):
        n, p = self.man.shape
        _, _, a_x = self._split_alpha(alp)

        q = self.x_base_0 + a_x
        ei, ev = jla.eigh(q.T@q)
        c = ((1/ei)[:, None]*((ev.T@(b.T@q + q.T@b)@ev)*(1/ei)[None, :]))/((1/ei**.5)[:, None] + (1/ei**.5)[None, :])
        
        return jnp.zeros_like(alp).at[4*n*p-2:].set((((b@ev)*(ei**(-.5))[None, :])@ev.T - ((q@ev)@c)@ev.T).reshape(-1))
        
    print(jnp.sum(FMODE.da_x_0(alp, dalp)[1]*xi))
    print(jnp.sum(FMODE.da_x_0_T(alp, xi)*dalp))

    ret6 = FMODE.adjoint_gradient(alp, None, jax_FG2, params[1:])
    print(ret6[-1].dot(dalp))


    alp0 = alp.at[-n*p:].set(0.)
    dalp0 = dalp.at[-n*p:].set(0.)

    
    def path_simulate_simple(self,
                             alp,
                             dalp,
                             path_pay_off,
                             final_pay_off,
                             params):
        """ Simplest version.
        No path sum, no variation of initial condition
        gradient is just reversed
        """
        t_final, n_div = params

        path_sum = 0
        x_i, dx_i = self.da_x_0(alp, dalp)
        # x_i = jnp.broadcast_to(x_0[:, ..., None], list(x_0.shape))
        # dx_i = jnp.broadcast_to(dx_0[:, ..., None], list(x_0.shape))
        
        scale = t_final/n_div
 
        for j in range(n_div):
            t = t_final*j/n_div
            vf, dvfx, dvfa = self.dxa_vector_field(t, x_i, alp, dx_i, dalp)

            z = x_i + vf*scale

            # need to update dz first
            dz = dx_i + (dvfx + dvfa)*scale
            x_i, dx_i = self.man.d_approx_nearest(z, dz)
            
            # print(f"{j} x_i={x_i}")

            if path_pay_off:
                path_sum += path_pay_off(t, x_i, alp)*t_final/n_div

        #  w_i += self.inner(t, x_i, alp, dx_i,  self.bsigma(t, x_i, alp, dB*jnp.sqrt(scale)))
                
        fpay, dfpayx, _ = final_pay_off(t_final, x_i, dx_i)
        # return path_sum, fpay, z, dz, dfpay
        return path_sum, fpay, x_i, path_sum + fpay, dfpayx

    n_div2 = 1000
    ret7a = path_simulate_simple(
        FMODE, alp0, dalp0, None, jax_FG2, [t_final, n_div2])

    ret7b = jax.jvp(lambda alp: path_simulate_simple(
        FMODE, alp, dalp0, None, jax_FG2, [t_final, n_div2])[1], (alp0,), (dalp0,))[1]

    ret7 = FMODE.adjoint_gradient(alp0, None, jax_FG2, [t_final, n_div2])
    print(ret7[-1].dot(dalp0))


    def euler_step(self, x0, t_0, t_final, n_div, drift, alp):
        x_i = x0.copy()
        scale = (t_final-t_0)/n_div
 
        for j in range(n_div):
            t = t_0 + j*scale
            vf = drift(t, x_i, alp)
            x_i += vf*scale
        return x_i

    xT = euler_step(FMODE, FMODE.x_base_0, 0., t_final, n_div, FMODE.vector_field, alp0)
    val, gfx, gfa = jax_FG2(t_final, xT, alp0)

    ret = jax.jvp(lambda alp0: jax_FG2(
        t_final,
        euler_step(FMODE, FMODE.x_base_0, 0., t_final, n_div, FMODE.vector_field, alp0), alp0)[0],
                  (alp0,), (dalp0,))[1]
    print(ret)
    
    # now adjoint
    retg = jax.grad(lambda alp0: jax_FG2(
        t_final,
        euler_step(FMODE, FMODE.x_base_0, 0, t_final, n_div, FMODE.vector_field, alp0), alp0)[0])(alp0)    

    mm = _mapply_alpha2(FMODE, t, x, a_drift_0, a_drift_1)
    print(mm@x.reshape(-1) - FMODE.vector_field(t, x, alp).reshape(-1))

    xAT = jnp.concatenate([xT.reshape(-1), gfx.reshape(-1), gfa.reshape(-1)])

    def split_xA(self, xA):
        n, p = self.man.shape
        return xA[:n*p].reshape(n, p), xA[n*p:2*n*p].reshape(n, p), xA[2*n*p:]

    def drift_reverse(t, xA, alp):
        n, p = FMODE.man.shape
        a_drift_0, a_drift_1, ax = FMODE._split_alpha(alp)

        x, A, AA = split_xA(FMODE, xA)
        m1 = jnp.diag((a_drift_0 + t*a_drift_1)[:n])
        m1 = m1.at[jnp.arange(0, n*p-1), jnp.arange(1, n*p)].set((a_drift_0 + t*a_drift_1)[n*p:])
        # m1 = - self.vector_field(t, x, alp)
        # vf, gvfx, gvfa = self.dxa_vector_field_adjoint(t, x, alp, A)
        vf = m1@x
        driftx = m1.T@A

        m1 = jnp.diag((a_drift_0 + t*a_drift_1)[:n])
        m1 = m1.at[jnp.arange(0, n*p-1), jnp.arange(1, n*p)].set((a_drift_0 + t*a_drift_1)[n*p:])

        drifta = - jax.grad(lambda dalp:
                            jnp.sum(FMODE.dxa_vector_field(t, x, alp, x, dalp)[2]*A))(alp)
        
        return jnp.concatenate([vf.reshape(-1), driftx.reshape(-1), drifta])
    
    drv = drift_reverse(t, xAT, alp0)
    
    x00 = euler_step(FMODE, xAT, t_final, 0., n_div, drift_reverse, alp0)

    def adjoint_gradient2(self,
                          alp,
                          fg_path_pay_off,
                          fg_final_pay_off,
                          params):
        """ Simulate the derivative using the pathwise method
        Two passes. First, generate the
        """
        t_final, n_div = params
        # p2 = 0.5
        # a_h = (2*p2*np.abs(np.log(t_final/n_div)))**.5

        x_0 = self.x_0(alp)
        x_i = x_0.copy()
        scale = t_final/n_div

        # forward pass
        for j in range(n_div):
            t = t_final*j/n_div
            vf = self.vector_field(t, x_i, alp)
            z = x_i + vf*scale
            x_i = self.man.approx_nearest(z)
        xT = x_i
        # backward pass
        f_final, egf_x, egf_alp = fg_final_pay_off(t_final, x_i, alp)
        a_i = self.man.aff_proj(x_i, egf_x)
        # adjoint process

        for j in range(n_div):
            t = t_final*(n_div-1-j)/n_div

            vf, gvfx, gvfa = self.dxa_vector_field_adjoint(t, x_i, alp, a_i)
            # z = x_i - vf*scale
            if fg_path_pay_off:
                f_path, eg_path_x, eg_path_a = fg_path_pay_off(t, x_i, alp)
                egf_alp += eg_path_a*scale + gvfa*scale
                x_i, a_i = self.man.cotangent_approx_nearest(
                    x_i, a_i, - vf*scale, (-gvfx - eg_path_x)*scale)
            else:
                egf_alp += gvfa*scale
                x_i, a_i = self.man.cotangent_approx_nearest(
                    x_i, a_i, - vf*scale, -gvfx*scale)
            # print(x_i, t)
        # at the end, x_i is close to x_0.
        # Do a projection to force
        egf_alp += self.da_x_0_T(alp, a_i)

        return f_final, xT, x_i, egf_alp
    

    ret0 = FMODE.adjoint_gradient(alp0, None, jax_FG2,  params[1:])
    print(jnp.sum(ret0[-1]*dalp0))

    ret7c = jax.jvp(lambda alp: path_simulate_simple(
        FMODE, alp, dalp0, None, jax_FG2, [t_final, n_div])[1], (alp0,), (dalp0,))[1]
    print(ret7c)
    # ok not quite that match. but works.
