import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import random, jvp, grad
from jax.numpy import zeros
from flax import nnx
import optax
from jmode.models.mid_point_flax import MidPoint
from jmode.utils.flax_utils import (
    flax_zeros_like, flax_update, flax_add, flax_random_like,
    dot_pytree, print_pytree)                                           

from jmode.manifolds.stiefel import Stiefel
from jmode.models.flax_parametrized_ode import (
    NeuralManifoldParameters,
    NeuralParametrizedODE)

from jmode.models.neural_stiefel_ipca import (
    stiefel_flax_random_like,
    aMLPManifoldParameters,
    aMLP,
    NeuralStiefelIpcaODE)


from jmode.utils.utils import (grand, make_complement_basis,
                               asym)


jax.config.update("jax_enable_x64", True)


def cz(a):
    return jnp.max(jnp.abs(a))


def loss_fn(alp: NeuralManifoldParameters,
            ode: NeuralStiefelIpcaODE,
            C: jnp.ndarray, Y: jnp.ndarray, extra_cfg):
    """ Objective function
    """
    dlt = 1e-2

    def fcost_t(t, w, alp):
        i = jnp.maximum(t//h, Y.shape[1]-1).astype(int)
        
        Xt = C[:, :, i]
        Yt = Y[:, i]

        GXY = jnp.einsum('ji,aj,a->i' , w, Xt, Yt)
        XTX = jnp.einsum('ij,ik->jk' , Xt, Xt)
        GXXG = jnp.einsum('ci,ca,ab->ib', w, XTX, w)
        return - jnp.sum(GXY*jla.solve(GXXG, GXY))


    def fcost_t2(t, w, alp):
        return fcost_t(t, w, alp) + dlt*jnp.sum(ode.vector_field(t, w, alp)**2)


    def egrad_cost_t(t, w, alp):
        i = jnp.maximum(t//h, Y.shape[1]-1).astype(int)
        
        Xt = C[:, :, i]
        Yt = Y[:, i]

        GXY = jnp.einsum('ji,aj,a->i', w, Xt, Yt)
        XTX = jnp.einsum('ij,ik->jk', Xt, Xt)
        GXXG = jnp.einsum('ci,ca,ab->ib', w, XTX, w)
        F = jla.solve(GXXG, GXY)
        return - 2*(Xt.T@Yt)[:, None]@F[None, :] + 2*(XTX@w@F)[:, None]@F[None, :]


    def egrad_cost_t2(t, w, alp):
        return egrad_cost_t(t, w, alp) \
            + ode.partial_x_vector_field_adjoint(t, w, alp, 2*dlt*ode.vector_field(t, w, alp))

    h = (extra_cfg[1] - extra_cfg[0])/Y.shape[1]
    ret = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   fcost_t2(t, w, alp),
                                   egrad_cost_t2(t, w, alp),
                                   ode.da_vector_field_adjoint(t, w, alp, 2*ode.vector_field(t, w, alp))),
                               lambda t, w, alp: (
                                   fcost_t(t, w, alp),
                                   egrad_cost_t(t, w, alp),
                                   jax.tree.map(jnp.zeros_like, alp)),
                               extra_cfg)

    # t0, t_final, n_div, n_inner = extra
    return ret[4], ret[-1]


def loss_no_grad(alp: NeuralManifoldParameters,
                 ode: NeuralStiefelIpcaODE,
                 C: jnp.ndarray, Y: jnp.ndarray, extra_cfg):
    """ Objective function
    """
    # y = Y[:, -1]
    # c = C[:, :, -1]
    dlt = 1e-2

    def fcost_t(t, w, alp):
        i = jnp.maximum(t//h, Y.shape[1]-1).astype(int)
        
        Xt = C[:, :, i]
        Yt = Y[:, i]

        GXY = jnp.einsum('ji,aj,a->i' , w, Xt, Yt)
        XTX = jnp.einsum('ij,ik->jk' , Xt, Xt)
        GXXG = jnp.einsum('ci,ca,ab->ib', w, XTX, w)
        return - jnp.sum(GXY*jla.solve(GXXG, GXY))


    def fcost_t2(t, w, alp):
        return fcost_t(t, w, alp) + dlt*jnp.sum(ode.vector_field(t, w, alp)**2)


    def egrad_cost_t(t, w, alp):
        i = jnp.maximum(t//h, Y.shape[1]-1).astype(int)
        
        Xt = C[:, :, i]
        Yt = Y[:, i]

        GXY = jnp.einsum('ji,aj,a->i', w, Xt, Yt)
        XTX = jnp.einsum('ij,ik->jk', Xt, Xt)
        GXXG = jnp.einsum('ci,ca,ab->ib', w, XTX, w)
        F = jla.solve(GXXG, GXY)
        return - 2*(Xt.T@Yt)[:, None]@F[None, :] + 2*(XTX@w@F)[:, None]@F[None, :]


    def egrad_cost_t2(t, w, alp):
        return egrad_cost_t(t, w, alp) + ode.partial_x_vector_field_adjoint(t, w, alp, 2*dlt*ode.vector_field(t, w, alp))

    h = (extra_cfg[1] - extra_cfg[0])/Y.shape[1]
    ret = ode.integrate(alp,
                        lambda t, w, alp: (
                            fcost_t2(t, w, alp),
                            egrad_cost_t2(t, w, alp),
                            ode.da_vector_field_adjoint(t, w, alp, 2*ode.vector_field(t, w, alp))),
                        lambda t, w, alp: (
                            fcost_t(t, w, alp),
                            egrad_cost_t(t, w, alp),
                            jax.tree.map(jnp.zeros_like, alp)),
                        extra_cfg)

    # t0, t_final, n_div, n_inner = extra
    return ret[-1]



@nnx.jit(donate_argnames=("alp", "optimizer"), static_argnames=("ode", "extra_cfg"))
def train_step(alp, optimizer, ode, C: jnp.ndarray, Y: jnp.ndarray, extra_cfg):
    # Automatically computes gradients for all items marked as nnx.Param
    loss, grads = loss_fn(alp, ode, C, Y, extra_cfg)
    optimizer.update(alp, grads)  # Mutates parameters in-place
    return loss


def test():
    rngs = nnx.Rngs(42)
    key = random.PRNGKey(0)

    n = 5
    p = 3
    metric_pars = jnp.array([1., .5])

    mnf = Stiefel((n, p), metric_pars)
    x, key = mnf.rand_point(key)
    AB, key = grand(key, (n, p))
    AB = AB.at[:p, :].set(asym(AB[:p, :]))

    def gen_vec(self, x, AB):
        x1p = make_complement_basis(x)
        return x@AB[:p, :] + x1p@AB[p:, :]

    vv = gen_vec(mnf, x, AB)
    print(mnf.aff_proj(x, vv) - vv)

    print(cz(mnf.tangent_map(x, AB) - vv))

    z_batch = jnp.ones((1, n))
    y_batch = jnp.ones((1, p))

    model = aMLP(mnf, rngs=rngs, dtype=jnp.float64)
    alp = aMLPManifoldParameters(model, mnf)

    w0, key = mnf.rand_point(key)
    print(model(w0))
    omg, key = mnf.rand_ambient(key)
    omg1, key = mnf.rand_ambient(key)
    omg2, key = mnf.rand_ambient(key)

    print(jax.jvp(lambda omg: jnp.sum(mnf.approx_nearest(omg)*omg2), (omg,), (omg1,))[1])    
    print(jnp.sum(omg1*mnf.d_approx_nearest_T(omg, omg2)))
    print(jnp.sum(mnf.d_approx_nearest(omg, omg1)[1]*omg2))

    t0 = 0.
    t_final = .5
    n_div = 2
    n_inner = 10
    extra_cfg = (t0, t_final, n_div, n_inner)

    ode = NeuralStiefelIpcaODE(mnf, MidPoint, (w0,))

    # 4. Bind a single optimizer to the joint container
    optimizer = nnx.Optimizer(alp, optax.adam(learning_rate=1e-3),
                              wrt=nnx.Param)

    # first - initial point
    gr1 = jax.grad(lambda alp: jnp.sum(ode.vector_field(0., w0, alp)**2))(alp)
    gr2 = ode.da_vector_field_adjoint(0., w0, alp, 2*ode.vector_field(0., w0, alp))
    # print(gr1.model.linear2.kernel)
    print_pytree(gr1)

    dlt = 1e-4
    # dalp = aMLPManifoldParameters(model, mnf)
    dalp = stiefel_flax_random_like(alp, rngs.params.normal)

    i_ret = ode.integrate(alp,
                          lambda t, w, alp: (
                              jnp.sum(ode.vector_field(t, w, alp)**2),
                              2*ode.partial_x_vector_field_adjoint(t, x, alp, ode.vector_field(t, w, alp)),
                              ode.da_vector_field_adjoint(t, x, alp, 2*ode.vector_field(t, w, alp))),
                          lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                             -2*z_batch.T@(y_batch - z_batch@w),
                                             jax.tree.map(jnp.zeros_like, alp)),
                          extra_cfg)

    alp1 = flax_add(alp, dalp, 1, dlt)
    # nnx.update(alp1, jax.tree.map(lambda a, b: a+dlt*b, nnx.state(alp),
    #                              nnx.state(dalp)))

    print(ode.man.d_approx_nearest(alp.ambient_x_0(ode.x_0_base), jax.jvp(lambda alp: alp.ambient_x_0(ode.x_0_base), (alp,), (dalp,))[1])[1])
    print((ode.x_0(alp1) - ode.x_0(alp))/dlt)
    print(ode.da_x_0(alp, dalp))

    i_ret1 = ode.integrate(alp1,
                           lambda t, w, alp: (
                               jnp.sum(ode.vector_field(t, w, alp)**2),
                               2*ode.partial_x_vector_field_adjoint(t, x, alp, ode.vector_field(t, w, alp)),
                               ode.da_vector_field_adjoint(t, x, alp, 2*ode.vector_field(t, w, alp))),
                           lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                              -2*z_batch.T@(y_batch - z_batch@w),
                                              jax.tree.map(jnp.zeros_like, alp)),
                           extra_cfg)

    print((i_ret1[-1] - i_ret[-1])/dlt)
    
    ret = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   jnp.sum(ode.vector_field(t, w, alp)**2),
                                   2*ode.partial_x_vector_field_adjoint(t, w, alp, ode.vector_field(t, w, alp)),
                                   ode.da_vector_field_adjoint(t, w, alp, 2*ode.vector_field(t, w, alp))),
                               lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                  -2*z_batch.T@(y_batch - z_batch@w),
                                                  jax.tree.map(jnp.zeros_like, alp)),
                               extra_cfg)

    print(dot_pytree(ret[-1], dalp))
    

def gen_Y_data(self, t0, h, C, alp, rnorm, sigma, n_inner):
    """ C is characterisitic
    C is given at points t0 to t_{n-1}
    Gamma is computed at points t0 to t_{n-1}
    noise and Y are at points t1 to t_n
    """
    t = t0
    n_ins, n_fea, n_time = C.shape

    mu = self.initialize_mu()
    W0 = self.x_0(alp)
    W = W0.copy()
    n_state = W.shape[1]

    Y = []

    for i in range(n_time):
        F = rnorm(shape=n_state)
        Y.append(C[:, :, i]@W@F + sigma*rnorm(shape=n_ins))
        W, mu = self.forward_step(t, h, W0, W, mu, alp, n_inner)
        W0 = W[...]

    return jnp.stack(Y, axis=1)


def cost_t(t, w, alp, Y, C, h):
    i = jnp.maximum(t//h, Y.shape[1]-1).astype(int)
    return jnp.sum((Y[:, i] - C[:, :, i]@w[:-1, :]@w[-1, :])**2)


def test_with_data():
    rngs = nnx.Rngs(42)
    key = random.PRNGKey(0)

    rnorm = rngs.params.normal
    # rngs.params.normal

    t0 = 0
    t_final = .25 # 3 months of data
    n_time = 60
    n_inner = 5
    h = (t_final - t0)/n_time
    sigma = 1e-1
    extra_cfg = (t0, t_final, n_time, n_inner)
    
    n_ins, n_fea = (100, 5)

    n_state = 3

    metric_pars = jnp.array([1., .5])
    mnf = Stiefel((n_fea, n_state), metric_pars)
    
    C = rnorm(shape=(n_ins, n_fea, n_time))
    W0, key = mnf.rand_point(key)

    ode = NeuralStiefelIpcaODE(mnf, MidPoint, (W0,))
    # generate a model
    model_gen = aMLP(mnf, rngs=rngs, dtype=jnp.float64)    
    alp_gen = aMLPManifoldParameters(model_gen, mnf)

    # generate data using the model
    Y = gen_Y_data(ode, t0, h, C, alp_gen, rnorm, sigma, n_inner)
    # self, t0, h, C, alp, rnorm, sigma, n_inner
    
    model = aMLP(mnf, rngs=rngs, dtype=jnp.float64)    
    alp = aMLPManifoldParameters(model, mnf)
    # 4. Bind a single optimizer to the joint container
    optimizer = nnx.Optimizer(alp, optax.adam(learning_rate=1e-3),
                              wrt=nnx.Param)

    ret = train_step(alp, optimizer, ode, C, Y, extra_cfg)

    dalp = stiefel_flax_random_like(alp, rngs.params.normal)
    dlt = 1e-5
    alp1 = flax_add(alp, dalp, 1, dlt)

    i_ret = loss_no_grad(alp, ode, C, Y, extra_cfg)
    i_ret1 = loss_no_grad(alp1, ode, C, Y, extra_cfg)
    a_ret = loss_fn(alp, ode, C, Y, extra_cfg)
    print((i_ret1 - i_ret)/dlt)
    print(dot_pytree(a_ret[-1], dalp))


    # train 1000 steps
    for i in range(1000):
        train_step(alp, optimizer, ode, C, Y, extra_cfg)

    ri_ret = loss_no_grad(alp, ode, C, Y, extra_cfg)
    ri_ret1 = loss_no_grad(flax_add(alp, dalp, 1, dlt), ode, C, Y, extra_cfg)
    ra_ret = loss_fn(alp, ode, C, Y, extra_cfg)
    print((ri_ret1 - ri_ret)/dlt)
    print(dot_pytree(ra_ret[-1], dalp))
        

def test_big():        
    rngs = nnx.Rngs(42)
    key = random.PRNGKey(0)

    rnorm = rngs.params.normal
    # rngs.params.normal

    t0 = 0
    t_final = .25 # 3 months of data
    n_time = 60
    n_inner = 5
    h = (t_final - t0)/n_time
    sigma = 1e-1
    extra_cfg = (t0, t_final, n_time, n_inner)
    
    n_ins, n_fea = (3000, 1000)

    n_state = 50

    metric_pars = jnp.array([1., .5])
    mnf = Stiefel((n_fea, n_state), metric_pars)
    
    C = rnorm(shape=(n_ins, n_fea, n_time))
    W0, key = mnf.rand_point(key)

    ode = NeuralStiefelIpcaODE(mnf, MidPoint, (W0,))
    # generate a model
    model_gen = aMLP(mnf, rngs=rngs, dtype=jnp.float64)    
    alp_gen = aMLPManifoldParameters(model_gen, mnf)

    # generate data using the model
    Y = gen_Y_data(ode, t0, h, C, alp_gen, rnorm, sigma, n_inner)
    # self, t0, h, C, alp, rnorm, sigma, n_inner
    
    model = aMLP(mnf, rngs=rngs, dtype=jnp.float64)    
    alp = aMLPManifoldParameters(model, mnf)
    # 4. Bind a single optimizer to the joint container
    optimizer = nnx.Optimizer(alp, optax.adam(learning_rate=1e-3),
                              wrt=nnx.Param)

    ret = train_step(alp, optimizer, ode, C, Y, extra_cfg)

    dalp = stiefel_flax_random_like(alp, rngs.params.normal)
    dlt = 1e-5
    alp1 = flax_add(alp, dalp, 1, dlt)

    i_ret = loss_no_grad(alp, ode, C, Y, extra_cfg)
    i_ret1 = loss_no_grad(alp1, ode, C, Y, extra_cfg)
    a_ret = loss_fn(alp, ode, C, Y, extra_cfg)
    print((i_ret1 - i_ret)/dlt)
    print(dot_pytree(a_ret[-1], dalp))


    # train 1000 steps
    for i in range(1000):
        train_step(alp, optimizer, ode, C, Y, extra_cfg)

    ri_ret = loss_no_grad(alp, ode, C, Y, extra_cfg)
    ri_ret1 = loss_no_grad(flax_add(alp, dalp, 1, dlt), ode, C, Y, extra_cfg)
    ra_ret = loss_fn(alp, ode, C, Y, extra_cfg)
    print((ri_ret1 - ri_ret)/dlt)
    print(dot_pytree(ra_ret[-1], dalp))
    print(ri_ret)
