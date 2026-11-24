from functools import partial
from typing import NamedTuple, Callable


import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import Array

from jmode.utils.utils import (grand, sym2, sym, asym, expmv_antisymmetric_thin)
from jmode.manifolds.stiefel import Stiefel

from ..core.parametrized_ode import ParametrizedODE


import jax.numpy as jnp


class StiefelLyapunovTimeVaryingODE(ParametrizedODE):
    """
    alpha in J and C
    So full alpha is actually n*(n-1)//2 + 1
    We will take alb to be a n times p matrix
    J=[[0, -alp^T], [alp, 0]]
    A(t) = exp(tJ)(D)exp(-tJ)
    b(t, X, alp) (I-XX.T)A + 2X@loskew(X.T@A@X)
    The cost is tr X.T@A@X - 2loskew(X.T@A@X), so just trace X.T@A@X
    """
    def __init__(self, man, ambient_integrator_class, static_pars):
        n, p = man.shape
        super().__init__(man, ambient_integrator_class, static_pars)
        self.D =  (3-jnp.arange(1, n+1))/n
        self.x_0_base = jnp.zeros((n, p)).at[:p, :].set(jnp.eye(p))

    def name(self):
        return "StiefelLyapunovTimeVaryingODE"

    @classmethod
    def loskew(cls, A):
        B = jnp.tril(A, -1)
        return B - B.T

    def x_0(self, alp):
        """ initial point
        """
        return self.man.approx_nearest(self.x_0_base)

    @jax.jit(static_argnums=(0,))
    def vector_field(self, t, x, alp):
        U, s, Vh = jla.svd(alp, full_matrices=False)
        p = x.shape[1]
        emtJx = expmv_antisymmetric_thin(U, s, Vh, -t, x)
        Ax = expmv_antisymmetric_thin(U, s, Vh, t, self.D[:, None]*emtJx) \
            + jnp.concatenate([-alp.T@x[p:, :], alp@x[:p, :]])
        xTAx = x.T@Ax
        return Ax - x@xTAx + 2*x@StiefelLyapunovTimeVaryingODE.loskew(xTAx)

    @jax.jit(static_argnums=(0,))    
    def xTAx(self, t, x, alp):
        p = x.shape[1]
        U, s, Vh = jla.svd(alp, full_matrices=False)
        emtJx = expmv_antisymmetric_thin(U, s, Vh, -t, x)
        Ax = expmv_antisymmetric_thin(U, s, Vh, t, self.D[:, None]*emtJx) \
            + jnp.concatenate([-alp.T@x[p:, :], alp@x[:p, :]])
        return x.T@Ax

    def da_x_0(self, alp, dalp):
        return jnp.zeros(self.shape)

    @partial(jax.jit, static_argnums=(0,))
    def initialize_mu(self):
        p = self.man.shape[1]
        return jnp.zeros((p, p))


class StiefelLyapunovRingOscillatorODE(ParametrizedODE):
    """
    alpha is a, omg, bt, sgm, d_arr and z_0
    compute sensitivity of the tops
    """
    def __init__(self, man, ambient_integrator_class, static_pars):
        n, p = man.shape
        super().__init__(man, ambient_integrator_class, static_pars)
        self.x_0_base = jnp.zeros((n, p)).at[:p, :].set(jnp.eye(p))

    def V(self, x):
        return x**2/2 + x**4/4

    def Vprime(self, x):
        return x + 4*x**3

    def name(self):
        return "StiefelLyapunovRingOscillatorODE"

    def x_0(self, alp):
        """ initial point
        """
        return self.man.approx_nearest(self.x_0_base)

    @jax.jit(static_argnums=(0,))
    def rhs(self, alp):
        n = self.shape[0]
        z = alp[:2*n]

        al, omg, bt, sgm = alp[2*n:2*n+4]
        dvec = alp[2*n+4:]
        e_1 = jnp.zeros(n).at[0].set(1.)
        return jnp.concatenate(
            [z[n+1:],
             - jnp.array([al*(z[0]**2-1)*z[n+1] - omg**2*z[0]]),
             - dvec*z[n+2:] - bt*(
                 self.Vprime(z[1:n+1] - jnp.roll(z[1:n+1], 1))
                 - self.Vprime(jnp.roll(z[1:n+1], -1) - z[1:n+1])) + sgm*e_1*z[1]])

    @jax.jit(static_argnums=(0,))
    def drhs(self, dz, alp):
        n = self.shape[0]
        z = alp[:2*n]
        return jax.jvp(lambda z: self.rhs(jnp.concatenate([z, alp[2*n:]])), (z,), (dz,))[1]

    @jax.jit(static_argnums=(0,))
    def A(self, x, alp):
        return jax.vmap(lambda dz: self.dhrs(dz, alp), in_axes=1)(x)

    @jax.jit(static_argnums=(0,))
    def vector_field(self, t, x, alp):
        Ax = self.A(x, alp)
        xTAx = x.T@Ax
        return Ax - x@xTAx + 2*x@StiefelLyapunovTimeVaryingODE.loskew(xTAx)

    @jax.jit(static_argnums=(0,))
    def xTAx(self, t, x, alp):
        return self.A(x, alp)

    def da_x_0(self, alp, dalp):
        return jnp.zeros(self.shape)

    @partial(jax.jit, static_argnums=(0,))
    def initialize_mu(self):
        p = self.man.shape[1]
        return jnp.zeros((p, p))
