from functools import partial


import jax
import jax.numpy as jnp
# import jax.numpy.linalg as jla

from jmode.utils.random import RandomKey
from jmode.utils.flax_utils import dot_pytree
from jax.numpy import zeros
from jmode.models.flax_unconstrained_parametrized_ode import (
    NeuralUnconstrainedODE)


from jmode.models.mid_point_flax import MidPoint

from jmode.manifolds.full_matrix import FullMatrix
from flax import nnx
import optax

jax.config.update("jax_enable_x64", True)


class NeuralNetwork(nnx.Module):
    def __init__(self, mnf, *, rngs: nnx.Rngs):
        n, p = mnf.shape
        self.linear1 = nnx.Linear(n*p, p, rngs=rngs)
        self.linear2 = nnx.Linear(p, p, rngs=rngs)
        self.linear3 = nnx.Linear(p, 2*n-1, rngs=rngs)

    def __call__(self, x):
        n, p = x.shape
        di = self.linear3(
            nnx.swish(self.linear2(nnx.swish(self.linear1(x.reshape(-1))))))
        # di = self.linear3(
        #    self.linear2(self.linear1(x.reshape(-1))))

        return (di)[:n][:, None]*x + jnp.zeros((n, p)).at[:-1, :].set(
            (di)[n:][:, None]*x[1:, :])


class JoinParams(nnx.Module):
    def __init__(self, model: nnx.Module, mnf: FullMatrix):
        self.model = model  # Holds network parameters (v1)
        self.man = mnf
        n, p = mnf.shape
        self.a_x_0 = nnx.Param(zeros((n, p)))

    def ambient_x_0(self, x_0_base):
        return x_0_base + self.a_x_0

    def ambient_vector_field(self, x):
        return self.model(x)

def zeros_like_module(module: nnx.Module) -> nnx.Module:
    """Creates a copy of an NNX module with all variables initialized to zero."""
    graphdef, state = nnx.split(module)
    zero_state = jax.tree.map(jnp.zeros_like, state)    
    return nnx.merge(graphdef, zero_state)


def loss_fn(alp: JoinParams,
            ode: NeuralUnconstrainedODE,
            z: jnp.ndarray, y: jnp.ndarray, extra_cfg):
    """ Objective function
    """
    ret = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   jnp.sum(ode.vector_field(t, w, alp)**2),
                                   2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                   ode.da_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp))),
                               lambda t, w, alp: (jnp.sum((y - z@w)**2),
                                                  -2*z.T@(y - z@w),
                                                  jax.tree.map(jnp.zeros_like, alp)),
                               extra_cfg)
    
    # t0, t_final, n_div, n_inner = extra
    return ret[4], ret[-1]


# 5. Compiled training step
@nnx.jit(donate_argnames=("alp", "optimizer"), static_argnames=("ode", "extra_cfg"))
def train_step(alp, optimizer, ode, z, y, extra_cfg):
    # Automatically computes gradients for all items marked as nnx.Param
    # loss, grads = nnx.value_and_grad(loss_fn)(problem, x)
    loss, grads = loss_fn(alp, ode, z, y, extra_cfg)
    optimizer.update(alp, grads)  # Mutates parameters in-place
    return loss


# Initialize components
def test():
    rngs = nnx.Rngs(42)
    key = RandomKey(0)

    n = 5
    p = 3

    mnf = FullMatrix((n, p))
    x = mnf.rand_point(key)

    model = NeuralNetwork(mnf, rngs=rngs)
    alp = JoinParams(model, mnf)

    w0 = mnf.rand_point(key)
    print(model(w0))
    
    # W0 = ipca_fit(problem.mnf, Z, Y)
    # problem.ode.set_x0_base(W0)
    ode = NeuralUnconstrainedODE(mnf, MidPoint, (w0,))

    # 4. Bind a single optimizer to the joint container
    optimizer = nnx.Optimizer(alp, optax.adam(learning_rate=1e-3),
                              wrt=nnx.Param)

    # Example run
    z_batch = jnp.ones((1, n))
    y_batch = jnp.ones((1, p))
    # t0, t_final, n_div, n_inner
    t0 = 0.
    t_final = .5
    n_div = 2
    n_inner = 10
    extra_cfg = (t0, t_final, n_div, n_inner)
    # loss_val = train_step(alp, optimizer, ode, z_batch, y_batch, extra_cfg)

    gr1 = jax.grad(lambda alp: jnp.sum(ode.vector_field(0., w0, alp)**2))(alp)
    gr2 = ode.da_vector_field_adj(0., w0, alp, 2*ode.vector_field(0., w0, alp))
    print(gr1.model.linear2.kernel)

    dlt = 1e-4
    dalp = JoinParams(model, mnf)

    i_ret = ode.integrate(alp,
                          lambda t, w, alp: (
                              jnp.sum(ode.vector_field(t, w, alp)**2),
                              2*ode.partial_x_vector_field_adj(t, x, alp, ode.vector_field(t, w, alp)),
                              ode.da_vector_field_adj(t, x, alp, 2*ode.vector_field(t, w, alp))),
                          lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                             -2*z_batch.T@(y_batch - z_batch@w),
                                             jax.tree.map(jnp.zeros_like, alp)),
                          extra_cfg)

    alp1 = zeros_like_module(alp)
    nnx.update(alp1, jax.tree.map(lambda a, b: a+dlt*b, nnx.state(alp),
                                  nnx.state(dalp)))

    i_ret1 = ode.integrate(alp1,
                           lambda t, w, alp: (
                               jnp.sum(ode.vector_field(t, w, alp)**2),
                               2*ode.partial_x_vector_field_adj(t, x, alp, ode.vector_field(t, w, alp)),
                               ode.da_vector_field_adj(t, x, alp, 2*ode.vector_field(t, w, alp))),
                           lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                              -2*z_batch.T@(y_batch - z_batch@w),
                                              jax.tree.map(jnp.zeros_like, alp)),
                           extra_cfg)

    print((i_ret1[-1] - i_ret[-1])/dlt)
    
    ret = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   jnp.sum(ode.vector_field(t, w, alp)**2),
                                   2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                   ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                               lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                  -2*z_batch.T@(y_batch - z_batch@w),
                                                  jax.tree.map(jnp.zeros_like, alp)),
                               extra_cfg)


    print(jax.jvp(lambda alp:
                  ode.integrate(alp,
                          lambda t, w, alp: (
                              jnp.sum(ode.vector_field(t, w, alp)**2),
                              2*ode.partial_x_vector_field_adj(t, x, alp, ode.vector_field(t, w, alp)),
                              ode.da_vector_field_adj(t, x, alp, 2*ode.vector_field(t, w, alp))),
                          lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                             -2*z_batch.T@(y_batch - z_batch@w),
                                             jax.tree.map(jnp.zeros_like, alp)),
                          extra_cfg)[-1], (alp,), (dalp,))[1])

    
    print(dot_pytree(ret[-1], dalp))
    
    
    ret2 = loss_fn(alp, ode, z_batch, y_batch, extra_cfg)

    ret2a = loss_fn(
        alp, ode, z_batch, y_batch, extra_cfg)
    
    
    train_step(alp, optimizer, ode, z_batch, y_batch, extra_cfg)



