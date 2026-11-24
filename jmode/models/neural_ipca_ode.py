from __future__ import annotations
from typing import cast, Type
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import jit, jvp, grad, random, vjp, Array
from jax.typing import DTypeLike

from jax.numpy import zeros
from flax import nnx
from jmode.utils.flax_utils import flax_zeros_like
#   , flax_update, flax_add, flax_random_like,
#    dot_pytree, print_pytree)

from jmode.manifolds.factor import Factor
from jmode.models.flax_parametrized_ode import (
    NeuralParametrizedODE)

type Numeric = float | Array


def dsvd(mat: Array, dmat: Array) -> tuple[Array, Array]:
    return jvp(lambda mat: jla.svd(mat), (mat,), (dmat,))


class aMLPManifoldParameters(nnx.Module):
    """ This class represent the overall parameters
    model is the Neural model from an aMLP class    
    """
    def __init__(self, model: nnx.Module, mnf: Factor) -> None:
        self.model = model  # Holds network parameters (v1)
        self.man = mnf
        n1, p = mnf.shape
        self.a_x_0 = nnx.Param(zeros((n1, p)))
        self.a_eta_0 = nnx.Param(zeros((n1-1-p, p)))

    def randomize_x_eta(self, rngs: nnx.Rngs, x_0_base: Array) -> None:
        """generate a point near x_0_base
        """
        n1, p = self.man.shape

        self.a_x_0 = nnx.Param(
            x_0_base + self.man.aff_proj(
                x_0_base,
                random.normal(rngs.params(), (n1, p))))
        self.a_eta_0 = nnx.Param(random.normal(rngs.params(), (n1-1-p, p)))

    def set_x_eta_0(self, x_0: Array, a_eta_0) -> None:
        """
        """
        n1, p = self.man.shape

        self.a_x_0 = nnx.Param(x_0)
        # self.a_eta_0 = nnx.Param(jnp.zeros(n1-1-p, p))
        self.a_eta_0 = nnx.Param(a_eta_0)

    @jit(static_argnums=(0,))
    def ambient_x_0(self) -> nnx.Param[Array]:
        # return x_0_base + self.a_x_0
        # map R^{n1-p, p} to a tangent vector.
        # then retract this tangent vector.
        # return x_0_base + self.man.tangent_map(x_0_base, self.a_x_0)
        n1, p = self.man.shape
        return self.a_x_0

    @jit(static_argnums=(0,))
    def ambient_vector_field(self, x: Array) -> Array:
        """ There are two parts. The stiefel/grassmann block is
        parallel transport of a tangent vector from Inp to x_0
        """
        n1, p = x.shape
        x_0 = self.man.approx_nearest(self.ambient_x_0())[:-1, :]
        v = jnp.zeros((n1-1, p)).at[p:, :].set(self.a_eta_0)
        # eta_0 = eta_0 - x_0@(x_0.T@eta_0)
        u, s, w = jla.svd(x_0[:p, :])
        eta_0 = (- jnp.zeros((n1-1, p)).at[:p, :].set(u)
                 - x_0@w.T)@jnp.diag(1/(1+s))@w@(x_0.T@v) + v

        return jnp.vstack([
            eta_0@(x_0.T@x[:-1, :]) - x_0@(eta_0.T@x[:-1, :]),
            self.model(x)])

    @jit(static_argnums=(0,))
    def dxa_ambient_vector_field(self, x: Array, dx: Array,
                                 dalp: aMLPManifoldParameters) \
            -> tuple[Array, Array, Array]:
        n1, p = x.shape
        x_0, dx_0 = \
            jvp(lambda
                alp: self.man.approx_nearest(alp.ambient_x_0())[:-1, :],
                (self,), (dalp,))

        v = jnp.zeros((n1-1, p)).at[p:, :].set(self.a_eta_0)
        dv = jnp.zeros((n1-1, p)).at[p:, :].set(dalp.a_eta_0)

        ret0 = dsvd(x_0[:p, :], dx_0[:p, :])
        u, s, w = ret0[0]
        du, ds, dw = ret0[1]

        eta_0 = (- jnp.zeros((n1-1, p)).at[:p, :].set(u)
                 - x_0@w.T)@jnp.diag(1/(1+s))@w@(x_0.T@v) + v
        deta_0 = (- jnp.zeros((n1-1, p)).at[:p, :].set(du)
                  - dx_0@w.T - x_0@dw.T)@jnp.diag(1/(1+s))@w@(x_0.T@v) \
            + (- jnp.zeros((n1-1, p)).at[:p, :].set(u)
               - x_0@w.T)@(jnp.diag(-ds/(1+s)**2)@w@(x_0.T@v)
                           + jnp.diag(1/(1+s))@dw@(x_0.T@v)
                           + jnp.diag(1/(1+s))@w@(dx_0.T@v + x_0.T@dv)
                           ) \
            + dv

        moret = jvp(lambda x: self.model(x), (x,), (dx,))

        return jnp.vstack([
            eta_0@(x_0.T@x[:-1, :]) - x_0@(eta_0.T@x[:-1, :]),
            moret[0]]), \
            jnp.vstack([
                eta_0@(x_0.T@dx[:-1, :]) - x_0@(eta_0.T@dx[:-1, :]),
                moret[1]
            ]), \
            jnp.vstack([
                deta_0@(x_0.T@x[:-1, :]) + eta_0@(dx_0.T@x[:-1, :])
                - dx_0@(eta_0.T@x[:-1, :]) - x_0@(deta_0.T@x[:-1, :]),
                jvp(
                    lambda alp: alp.model(x), (self,), (dalp,))[1]])


class aMLP(nnx.Module):
    """ This class is for a neural model.
        Returning the neural calculation using the paramenters and the manifold position x
        parametrize a (n+1)*p matrix $(X, b)$
        The MLP takes as input the n-dimensional vector X*b.T, and output a p dimensional vector
    """
    def __init__(self, mnf: Factor, *, rngs: nnx.Rngs, dtype: DTypeLike=jnp.float32) -> None:
        n1, p = mnf.shape[0], mnf.shape[1]
        self.linear1 = nnx.Linear(n1-1, p, rngs=rngs, param_dtype=dtype)
        self.linear2 = nnx.Linear(p, p, rngs=rngs, param_dtype=dtype)
        self.linear3 = nnx.Linear(p, n1, rngs=rngs, param_dtype=dtype)

    def set_zero(self):
        self.linear1.kernel[...] = jnp.zeros_like(self.linear1.kernel[...])
        self.linear1.bias[...] = jnp.zeros_like(self.linear1.bias[...])
        self.linear2.kernel[...] = jnp.zeros_like(self.linear2.kernel[...])
        self.linear2.bias[...] = jnp.zeros_like(self.linear2.bias[...])
        self.linear3.kernel[...] = jnp.zeros_like(self.linear3.kernel[...])
        self.linear3.bias[...] = jnp.zeros_like(self.linear3.bias[...])

    @jit(static_argnums=(0,))
    def __call__(self, x: Array) -> Array:
        return self.linear3(
            nnx.swish(self.linear2(nnx.swish(self.linear1(x[:-1, :]@x[-1, :])))))@x


class NeuralIpcaODE(NeuralParametrizedODE):
    """
    NeuralIpcaOde
    A vector field projecting down to a geodesic
    on the Grassmann and a neural ODE on the fiber
    """
    def __init__(self, man: Factor,
                 ambient_integrator_class: Type, static_pars: list) -> None:
        n, p = man.shape
        # super().__init__(man, ambient_integrator_class, static_pars)
        self.man: Factor = man
        self.ambient_integrator = ambient_integrator_class(self)
        self.static_pars = static_pars
        self.tol = 1e-12

    def name(self) -> str:
        return f"NeuralIpcaODE {(self.man.shape[0]-1, self.man.shape[1])}"

    @jit(static_argnums=(0,))
    def x_0(self, alp: aMLPManifoldParameters) -> Array:
        """ initial point
        """
        return self.man.approx_nearest(alp.ambient_x_0())

    @jit(static_argnums=(0,))
    def da_x_0(self, alp: aMLPManifoldParameters, dalp: aMLPManifoldParameters) \
            -> Array:
        return self.man.d_approx_nearest(
            alp.ambient_x_0(),
            jvp(lambda alp: alp.ambient_x_0(),
                (alp,), (dalp,))[1])

    @jit(static_argnums=(0,))
    def da_x_0_T(self, alp: aMLPManifoldParameters, b: Array) -> aMLPManifoldParameters:
        # b1 = self.man.d_approx_nearest_T(alp.ambient_x_0(self.x_0_base), b)
        # return grad(lambda alp: jnp.sum(alp.ambient_x_0(self.x_0_base)*b1))(alp)
        ret = cast(aMLPManifoldParameters, flax_zeros_like(alp))
        
        ret.a_x_0.value = self.man.d_approx_nearest_T(alp.a_x_0, b)
        return ret

    @jit(static_argnums=(0,))
    def initialize_mu(self) -> Array:
        p = self.man.shape[1]
        return zeros((p, p))

    @jit(static_argnums=(0,))
    def vector_field(self, t: Numeric, x: Array, alp: aMLPManifoldParameters) \
            -> Array:
        return self.man.hproj(x, alp.ambient_vector_field(x))

    @jit(static_argnums=(0,))
    def dxa_vector_field(self, t: Numeric, x: Array,
                         alp: aMLPManifoldParameters,
                         dx: Array, dalp: aMLPManifoldParameters) \
            -> tuple[Array, Array, aMLPManifoldParameters]:
        ret_alp = alp.dxa_ambient_vector_field(x, dx, dalp)

        return self.man.hproj(x, ret_alp[0]), \
            self.man.d_hproj(x, dx, alp.ambient_vector_field(x)) \
            + self.man.hproj(x, ret_alp[1]), \
            self.man.hproj(x, ret_alp[2])

    @jit(static_argnums=(0,))
    def da_vector_field_adj(self, t: Numeric, x: Array,
                            alp: aMLPManifoldParameters, pp: Array) \
            -> aMLPManifoldParameters:
        # a1 = self.man.aff_proj_T(x, pp)
        # return grad(lambda alp: self.man.inner_ambient(
        #    alp.ambient_vector_field(x, self.x_0_base), a1))(alp)
        return vjp(lambda alp: self.vector_field(t, x, alp), alp)[1](pp)[0]
        
