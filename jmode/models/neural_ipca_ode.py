import jax
import jax.numpy as jnp
# import jax.numpy.linalg as jla
from jax import jvp, grad
from jax.numpy import zeros
from flax import nnx
# from jmode.utils.flax_utils import (
#    flax_zeros_like, flax_update, flax_add, flax_random_like,
#    dot_pytree, print_pytree)

from jmode.manifolds.grass_factor import GrassFactor
from jmode.models.flax_parametrized_ode import (
    NeuralParametrizedODE)


class aMLPManifoldParameters(nnx.Module):
    def __init__(self, model: nnx.Module, mnf: GrassFactor):
        self.model = model  # Holds network parameters (v1)
        self.man = mnf
        n1, p = mnf.shape
        self.a_x_0 = nnx.Param(zeros((n1-p, p)))

    def ambient_x_0(self, x_0_base):
        # return x_0_base + self.a_x_0
        return x_0_base + self.man.tangent_map(x_0_base, self.a_x_0)

    def ambient_vector_field(self, x):
        return self.model(x)


class aMLP(nnx.Module):
    def __init__(self, mnf, *, rngs: nnx.Rngs, dtype=jnp.float32):
        n1, p = mnf.shape
        self.linear1 = nnx.Linear(n1*p, p, rngs=rngs, param_dtype=dtype)
        self.linear2 = nnx.Linear(p, p, rngs=rngs, param_dtype=dtype)
        self.linear3 = nnx.Linear(p, 2*n1-1, rngs=rngs, param_dtype=dtype)

    def __call__(self, x):
        n, p = x.shape
        di = self.linear3(
            nnx.swish(self.linear2(nnx.swish(self.linear1(x.reshape(-1))))))
        # di = self.linear3(
        #    self.linear2(self.linear1(x.reshape(-1))))

        return (di)[:n][:, None]*x + jnp.zeros((n, p)).at[:-1, :].set(
            (di)[n:][:, None]*x[1:, :])


class NeuralIpcaODE(NeuralParametrizedODE):
    """
    NeuralIpcaOde
    """
    def __init__(self, man, ambient_integrator_class, static_pars):
        n, p = man.shape
        super().__init__(man, ambient_integrator_class, static_pars)
        # self.btpars = jnp.array([static_pars[0], static_pars[1]])
        self.x_0_base = static_pars[0]

    def name(self):
        return f"NeuralIpcaODE {(self.shape[0]-1, self.shape[1])}"

    def x_0(self, alp):
        """ initial point
        """
        return self.man.approx_nearest(alp.ambient_x_0(self.x_0_base))

    def da_x_0(self, alp, dalp):
        return self.man.d_approx_nearest(
            alp.ambient_x_0(self.x_0_base),
            jvp(lambda alp: alp.ambient_x_0(self.x_0_base),
                (alp,), (dalp,))[1])

    def da_x_0_T(self, alp, b):
        b1 = self.man.d_approx_nearest_T(alp.ambient_x_0(self.x_0_base), b)
        return grad(lambda alp: jnp.sum(alp.ambient_x_0(self.x_0_base)*b1))(alp)

    @jax.jit(static_argnums=(0,))
    def initialize_mu(self):
        p = self.man.shape[1]
        return zeros((p, p))
