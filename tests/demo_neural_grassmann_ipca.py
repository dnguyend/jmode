import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import random
# from jax.numpy import zeros
from flax import nnx
import optax
from jmode.models.mid_point_flax import MidPoint
from jmode.utils.flax_utils import (
    flax_add, flax_random_like,
    dot_pytree, print_pytree)


from jmode.manifolds.grassmann import Grassmann
from jmode.models.flax_parametrized_ode import (
    NeuralManifoldParameters)

from jmode.utils.utils import (grand, make_complement_basis)
from jmode.models.neural_grassmann_ipca import (
    aMLPManifoldParameters,
    aMLP,
    NeuralGrassmannIpcaODE)


jax.config.update("jax_enable_x64", True)


def cz(a):
    return jnp.max(jnp.abs(a))


def cost_gamma(Gamma, data):
    X, Y = data

    def do_one(Xt, Yt):
        # -jnp.sum((Gamma_h.T@X[:, :, i].T@Y[:, i])*jla.solve(Gamma_h.T@X[:, :, i].T@X[:, :, i]@Gamma_h, Gamma_h.T@X[:, :, i].T@Y[:, i]))

        GXY = jnp.einsum('ji,aj,a->i' , Gamma, Xt, Yt)
        XTX = jnp.einsum('ij,ik->jk' , Xt, Xt)
        GXXG = jnp.einsum('ci,ca,ab->ib' , Gamma, XTX, Gamma)
        return - jnp.sum(GXY*jla.solve(GXXG, GXY))

    return jax.vmap(do_one, (2, 1))(X, Y).sum()


def egrad_cost_gamma(Gamma, data):
    X, Y = data

    def do_one(Xt, Yt):
        # -jnp.sum((Gamma_h.T@X[:, :, i].T@Y[:, i])*jla.solve(Gamma_h.T@X[:, :, i].T@X[:, :, i]@Gamma_h, Gamma_h.T@X[:, :, i].T@Y[:, i]))

        GXY = jnp.einsum('ji,aj,a->i' , Gamma, Xt, Yt)
        XTX = jnp.einsum('ij,ik->jk' , Xt, Xt)
        GXXG = jnp.einsum('ci,ca,ab->ib' , Gamma, XTX, Gamma)
        F = jla.solve(GXXG, GXY)
        return - 2*(Xt.T@Yt)[:, None]@F[None, :] + 2*(XTX@Gamma@F)[:, None]@F[None, :]

    return jnp.sum(jax.vmap(do_one, (2, 1))(X, Y), axis=0)
    


def loss_fn(alp: NeuralManifoldParameters,
            ode: NeuralGrassmannIpcaODE,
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
                 ode: NeuralGrassmannIpcaODE,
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





# Initialize components
def test():
    rngs = nnx.Rngs(42)
    key = random.PRNGKey(0)

    # rnorm = nnx.RngStream(rngs)
    # rngs.params.normal

    n = 5
    p = 3

    mnf = Grassmann((n, p))
    x, key = mnf.rand_point(key)
    B, key = grand(key, (n-p, p))

    def gen_vec(self, x, B):
        return make_complement_basis(x)@B

    vv = gen_vec(mnf, x, B)
    print(cz(mnf.aff_proj(x, vv) - vv))

    from jmode.utils.utils import (esqrtm)

    def tangent_map(self, x, par):
        """ par
        """
        n1, p = x.shape
        P = esqrtm(x[:p, :].T@x[:p, :])
        return jnp.concatenate([- (x[:p, :]@jla.solve(P, x[p:, :].T))@par,
                                par - (x[p:, :]@jla.solve(P + jnp.eye(p),
                                                          x[p:, :].T))@par],
                               axis=0)
    
    print(cz(mnf.tangent_map(x, B) - vv))

    model = aMLP(mnf, rngs=rngs, dtype=jnp.float64)
    alp = aMLPManifoldParameters(model, mnf)

    z_batch = jnp.ones((1, n))
    y_batch = jnp.ones((1, p))

    w0, key = mnf.rand_point(key)
    print(model(w0))
    omg, key = mnf.rand_ambient(key)
    omg1, key = mnf.rand_ambient(key)
    omg2, key = mnf.rand_ambient(key)
    
    print(jax.jvp(lambda omg: jnp.sum(mnf.approx_nearest(omg)*omg2), (omg,), (omg1,))[1])
    print(jnp.sum(mnf.d_approx_nearest(omg, omg1)[1]*omg2))
    print(jnp.sum(omg1*mnf.d_approx_nearest_T(omg, omg2)))

    t0 = 0.
    t_final = .5
    n_div = 2
    n_inner = 10
    extra_cfg = (t0, t_final, n_div, n_inner)

    ode = NeuralGrassmannIpcaODE(mnf, MidPoint, (w0,))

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
    i_ret = ode.integrate(alp,
                          lambda t, w, alp: (
                              jnp.sum(ode.vector_field(t, w, alp)**2),
                              2*ode.partial_x_vector_field_adjoint(t, x, alp, ode.vector_field(t, w, alp)),
                              ode.da_vector_field_adjoint(t, x, alp, 2*ode.vector_field(t, w, alp))),
                          lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                             -2*z_batch.T@(y_batch - z_batch@w),
                                             jax.tree.map(jnp.zeros_like, alp)),
                          extra_cfg)

    dalp = flax_random_like(alp, rngs.params.normal)    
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
    
    ret2 = loss_fn(alp, ode, z_batch, y_batch, extra_cfg)

    ret2a = loss_fn(
        alp, ode, z_batch, y_batch, extra_cfg)
    
    train_step(alp, optimizer, ode, z_batch, y_batch, extra_cfg)
    

    """
    W0 = ipca_fit(problem.mnf, Z, Y)
    problem.ode.set_x0_base(W0)
    ode = NeuralIpcaOde(mnf)

    # 4. Bind a single optimizer to the joint container
    optimizer = nnx.ModelAndOptimizer(problem, optax.adam(learning_rate=1e-3),
                                      wrt=nnx.Param)

    # Example run
    x_batch = jnp.ones((1, 10))
    loss_val = train_step(problem, optimizer, x_batch)
    """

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

    mnf = Grassmann((n_fea, n_state))
    C = rnorm(shape=(n_ins, n_fea, n_time))
    W0, key = mnf.rand_point(key)

    ode = NeuralGrassmannIpcaODE(mnf, MidPoint, (W0,))
    # generate a model
    model_gen = aMLP(mnf, rngs=rngs, dtype=jnp.float64)
    alp_gen = aMLPManifoldParameters(model_gen, mnf)

    # generate data using the model
    Y = gen_Y_data(ode, t0, h, C, alp_gen, rnorm, sigma, n_inner)
    # self, t0, h, C, alp, rnorm, sigma, n_inner

    
    # not doing much
    # print(jax.grad(lambda w: jnp.sum(ode.vector_field(t0, w, alp)[:-1, :]**2))(W0))
    
    model = aMLP(mnf, rngs=rngs, dtype=jnp.float64)    
    alp = aMLPManifoldParameters(model, mnf)
    # 4. Bind a single optimizer to the joint container
    optimizer = nnx.Optimizer(alp, optax.adam(learning_rate=1e-3),
                              wrt=nnx.Param)

    # ret = train_step(alp, optimizer, ode, C, Y, extra_cfg)

    dalp = flax_random_like(alp, rngs.params.normal)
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
    # n_state = 20

    mnf = Grassmann((n_fea, n_state))
    C = rnorm(shape=(n_ins, n_fea, n_time))
    W0, key = mnf.rand_point(key)

    ode = NeuralGrassmannIpcaODE(mnf, MidPoint, (W0,))
    # generate a model
    model_gen = aMLP(mnf, rngs=rngs, dtype=jnp.float64)
    alp_gen = aMLPManifoldParameters(model_gen, mnf)

    # generate data using the model
    Y = gen_Y_data(ode, t0, h, C, alp_gen, rnorm, sigma, n_inner)
    # self, t0, h, C, alp, rnorm, sigma, n_inner

    
    # not doing much
    # print(jax.grad(lambda w: jnp.sum(ode.vector_field(t0, w, alp)[:-1, :]**2))(W0))
    
    model = aMLP(mnf, rngs=rngs, dtype=jnp.float64)
    alp = aMLPManifoldParameters(model, mnf)
    # 4. Bind a single optimizer to the joint container
    optimizer = nnx.Optimizer(alp, optax.adam(learning_rate=1e-3),
                              wrt=nnx.Param)

    # ret = train_step(alp, optimizer, ode, C, Y, extra_cfg)

    dalp = flax_random_like(alp, rngs.params.normal)
    dlt = 1e-5
    alp1 = flax_add(alp, dalp, 1, dlt)
        
    i_ret = loss_no_grad(alp, ode, C, Y, extra_cfg)
    i_ret1 = loss_no_grad(alp1, ode, C, Y, extra_cfg)
    a_ret = loss_fn(alp, ode, C, Y, extra_cfg)
    print(i_ret)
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

    for i in range(5000):
        train_step(alp, optimizer, ode, C, Y, extra_cfg)

    rri_ret = loss_no_grad(alp, ode, C, Y, extra_cfg)
    rri_ret1 = loss_no_grad(flax_add(alp, dalp, 1, dlt), ode, C, Y, extra_cfg)
    rra_ret = loss_fn(alp, ode, C, Y, extra_cfg)
    print((rri_ret1 - rri_ret)/dlt)
    print(dot_pytree(rra_ret[-1], dalp))

    print(rri_ret)
    
