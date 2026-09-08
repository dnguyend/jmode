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

from jmode.utils.random import RandomKey
from jmode.utils.utils import sym

from jmode.manifolds.factor import Factor
from jmode.models.flax_parametrized_ode import (
    NeuralManifoldParameters,
    NeuralParametrizedODE)
from jmode.models.neural_ipca_ode import (
    aMLPManifoldParameters,
    aMLP,
    NeuralIpcaODE)


from jmode.utils.utils import (grand, make_complement_basis,
                               asym)


jax.config.update("jax_enable_x64", True)


def cz(a):
    return jnp.max(jnp.abs(a))



def loss_fn_0(alp: NeuralManifoldParameters,
              ode: NeuralIpcaODE,
              C: jnp.ndarray, Y: jnp.ndarray, extra_cfg):
    """ Objective function
    """
    ret = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   jnp.sum(ode.vector_field(t, w, alp)**2),
                                   2*ode.partial_x_vector_field_adjoint(t, w, alp, ode.vector_field(t, w, alp)),
                                   ode.da_vector_field_adjoint(t, w, alp, 2*ode.vector_field(t, w, alp))),
                               lambda t, w, alp: (jnp.sum((Y - C@w)**2),
                                                  -2*C.T@(Y - C@w),
                                                  jax.tree.map(jnp.zeros_like, alp)),
                               extra_cfg)
    
    return ret[4], ret[-1]

                         
@nnx.jit(donate_argnames=("alp", "optimizer"), static_argnames=("ode", "extra_cfg"))
def train_step_0(alp, optimizer, ode, z: jnp.ndarray, y: jnp.ndarray, extra_cfg):
    # Automatically computes gradients for all items marked as nnx.Param
    loss, grads = loss_fn_0(alp, ode, z, y, extra_cfg)
    optimizer.update(alp, grads)  # Mutates parameters in-place
    return loss


def loss_fn_1(alp: NeuralManifoldParameters,
            ode: NeuralIpcaODE,
            C: jnp.ndarray, Y: jnp.ndarray, extra_cfg):
    """ Objective function
    """
    y = Y[:, -1]
    c = C[:, :, -1]
    ret = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   jnp.sum(ode.vector_field(t, w, alp)**2),
                                   2*ode.partial_x_vector_field_adjoint(t, w, alp, ode.vector_field(t, w, alp)),
                                   ode.da_vector_field_adjoint(t, w, alp, 2*ode.vector_field(t, w, alp))),
                               lambda t, w, alp: (
                                   jnp.sum((y - c@w[:-1, :]@w[-1, :])**2),
                                   jnp.concatenate(
                                       [- 2*C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])[:, None]@w[-1:, :],
                                        -2*(w[:-1, :].T@C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :]))[None, :]], axis=0),
                                   jax.tree.map(jnp.zeros_like, alp)),
                               extra_cfg)

    # t0, t_final, n_div, n_inner = extra
    return ret[4], ret[-1]


def loss_fn(alp: NeuralManifoldParameters,
            ode: NeuralIpcaODE,
            C: jnp.ndarray, Y: jnp.ndarray, extra_cfg):
    """ Objective function
    """
    dlt = 1e-2
    t0 = extra_cfg[0]
    
    def fcost_t(t, w, alp, t0):
        # i = jnp.minimum((t-t0)//h, Y.shape[1]-1).astype(int)
        i = jnp.rint(jnp.minimum((t-t0)/h, Y.shape[1]-1)).astype(int)

        return jnp.sum((Y[:, i] - C[:, :, i]@w[:-1, :]@w[-1, :])**2) \
            + dlt*jnp.sum(ode.vector_field(t, w, alp)**2)
    
    h = (extra_cfg[1] - extra_cfg[0])/Y.shape[1]
    ret = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   fcost_t(t, w, alp, t0),
                                   jax.grad(lambda w: fcost_t(t, w, alp, t0))(w),
                                   jax.grad(lambda alp: fcost_t(t, w, alp, t0))(alp)),
                               lambda t, w, alp: (
                                   0., jnp.zeros_like(w),
                                   jax.tree.map(jnp.zeros_like, alp)),
                               extra_cfg)

    # t0, t_final, n_div, n_inner = extra
    return ret[4], ret[-1], ret[1]


def loss_nograd(alp: NeuralManifoldParameters,
                ode: NeuralIpcaODE,
                C: jnp.ndarray, Y: jnp.ndarray, extra_cfg):
    """ Objective function
    """
    dlt = 1e-2
    t0 = extra_cfg[0]
    
    def fcost_t(t, w, alp, t0):
        # i = jnp.minimum((t-t0)//h, Y.shape[1]-1).astype(int)
        i = jnp.rint(jnp.minimum((t-t0)/h, Y.shape[1]-1)).astype(int)

        return jnp.sum((Y[:, i] - C[:, :, i]@w[:-1, :]@w[-1, :])**2) \
            + dlt*jnp.sum(ode.vector_field(t, w, alp)**2)
    
    h = (extra_cfg[1] - extra_cfg[0])/Y.shape[1]
    ret = ode.integrate(alp,
                        lambda t, w, alp: (
                            fcost_t(t, w, alp, t0),
                            jax.grad(lambda w: fcost_t(t, w, alp, t0))(w),
                            jax.grad(lambda alp: fcost_t(t, w, alp, t0))(alp)),
                        lambda t, w, alp: (
                            0., jnp.zeros_like(w),
                            jax.tree.map(jnp.zeros_like, alp)),
                        extra_cfg)

    return ret[-1], ret[0]


def loss_check(alp: NeuralManifoldParameters,
               ode: NeuralIpcaODE,
               C: jnp.ndarray, Y: jnp.ndarray, cfg):
    """ Objective function
    """
    dlt = 1e-2
    t0, t_final, n_train, n_out, n_inner = cfg

    def gr_proj(x, omg):
        return omg - x@(x.T@omg)

    def translate_eta(x0, x1, alp):
        n1, p = ode.man.shape
        Inp = jnp.zeros((n1-1, p)).at[:p, :].set(jnp.eye(p))
        vInp = jnp.zeros((n1-1, p)).at[p:, :].set(alp.a_eta_0[...])
        eta_0 = Factor.grass_transport(Inp, x0, vInp)
        eta_1 = gr_proj(x1, eta_0@(x0.T@x1) - x0@(eta_0.T@x1))
        return Factor.grass_transport(x1, Inp, eta_1)[p:, :]
    
    def fcost_t(t, w, alp, Y, C, t0):
        # i = jnp.minimum((t-t0)//h, Y.shape[1]-1).astype(int)
        i = jnp.rint(jnp.minimum((t-t0)/h, Y.shape[1]-1)).astype(int)

        return jnp.sum((Y[:, i] - C[:, :, i]@w[:-1, :]@w[-1, :])**2) \
            + dlt*jnp.sum(ode.vector_field(t, w, alp)**2)
    
    h = (cfg[1] - cfg[0])/Y.shape[1]
    ret = ode.integrate(alp,
                        lambda t, w, alp: (
                            fcost_t(t, w, alp, Y[:, :n_train], C[:, :, :n_train], t0),
                            jax.grad(lambda w: fcost_t(t, w, alp, Y[:, :n_train], C[:, :, :n_train], t0))(w), 
                            jax.grad(lambda alp: fcost_t(t, w, alp, Y[:, :n_train], C[:, :, :n_train], t0))(alp)),
                        lambda t, w, alp: (
                            0.,
                            jnp.zeros_like(w),
                            jax.tree.map(jnp.zeros_like, alp)),
                        (t0, t0+n_train*h, n_train, n_inner))
    y_train = ret[0]
    ret_all = ode.integrate(alp,
                            lambda t, w, alp: (
                                fcost_t(t, w, alp, Y, C, t0),
                                jax.grad(lambda w: fcost_t(t, w, alp, Y, C, t0))(w), 
                                jax.grad(lambda alp: fcost_t(t, w, alp, Y, C, t0))(alp)),
                            lambda t, w, alp: (
                                0.,
                                jnp.zeros_like(w),
                                jax.tree.map(jnp.zeros_like, alp)),
                            (t0, t0+(n_train+n_out)*h, n_train+n_out, n_inner))
    
    ode_out = NeuralIpcaODE(ode.man, MidPoint, (y_train,))
    alp_out = nnx.clone(alp)
    # alp_out.a_x_0.value = jnp.zeros_like(alp_out.a_x_0[...])
    alp_out.a_x_0.value = y_train[...]
    alp_out.a_eta_0.value = translate_eta(ode.x_0(alp)[:-1, :], y_train[:-1, :], alp)
    
    ret_out = ode_out.integrate(alp_out,
                                lambda t, w, alp: (
                                    fcost_t(t, w, alp, Y[:, n_train:], C[:, :, n_train:], t0+n_train*h),
                                    jax.grad(lambda w: fcost_t(t, w, alp, Y[:, n_train:], C[:, :, n_train:], t0+n_train*h))(w),
                                    jax.grad(lambda alp: fcost_t(t, w, alp, Y[:, n_train:], C[:, :, n_train:], t0+n_train*h))(alp)),
                                lambda t, w, alp: (
                                    0.,
                                    jnp.zeros_like(w),
                                    jax.tree.map(jnp.zeros_like, alp)),
                                (t0+n_train*h, t0+(n_train+n_out)*h, n_out, n_inner))
    return ret, ret_all, ret_out
    
    
    


    



@nnx.jit  # Use nnx.jit instead of jax.jit to natively support NNX modules
def safe_update(model, loss):
    is_nan = jnp.isnan(loss)
    dlt = 1e-7
    
    def true_fn(m):
        for path, param in nnx.iter_graph(m):
            if isinstance(param, nnx.Param):
                param.value = dlt*jnp.ones(param.shape)
        return m

    def false_fn(m):
        return m

    model = nnx.cond(is_nan, true_fn, false_fn, model)
    return model


@nnx.jit(donate_argnames=("optimizer"), static_argnames=("ode", "extra_cfg"))
def train_step(alp, optimizer, ode, C: jnp.ndarray, Y: jnp.ndarray, extra_cfg):
    # Automatically computes gradients for all items marked as nnx.Param
    loss, grads, y_final = loss_fn(alp, ode, C, Y, extra_cfg)
    grads = safe_update(grads, loss)
    
    optimizer.update(alp, grads)  # Mutates parameters in-place
    # params = nnx.state(alp, nnx.Param)
    # params.a_x_0.value = ode.man.aff_proj(ode.x_0_base, params.a_x_0[...])
    # nnx.update(alp, params)
    return loss


def test():
    rngs = nnx.Rngs(42)
    key = RandomKey(0)

    # rnorm = nnx.RngStream(rngs)
    # rngs.params.normal

    n = 5
    p = 3
    metric_pars = jnp.array([1., .5, 1])

    mnf = Factor((n+1, p), metric_pars)
    x = mnf.rand_point(key)
    B = key.randn((n+1-p, p))

    def gen_vec(self, x, B):
        alp0, alp1, alp2 = self.metric_pars
        x1p = make_complement_basis(x[:-1, :])
        return jnp.concatenate(
            [alp2/alp1*x[:-1, :]@asym(B[-1:, :].T@x[-1:, :]) + x1p@B[:-1, :],
             B[-1:, :]], axis=0)

    vv = gen_vec(mnf, x, B)
    print(mnf.hproj(x, vv) - vv)

    print(cz(mnf.tangent_map(x, B) - vv))

    model = aMLP(mnf, rngs=rngs, dtype=jnp.float64)
    alp = aMLPManifoldParameters(model, mnf)

    z_batch = jnp.ones((1, n+1))
    y_batch = jnp.ones((1, p))

    w0 = mnf.rand_point(key)
    print(model(w0))
    omg = mnf.rand_ambient(key)
    omg1 = mnf.rand_ambient(key)
    omg2 = mnf.rand_ambient(key)

    # grad is nan if dont randomize. Why ? b/c eigenvalues are not distinct
    alp.randomize_x_eta(rngs, w0)
    
    print(jnp.sum(omg1*mnf.d_approx_nearest_T(omg, omg2)))
    print(jnp.sum(mnf.d_approx_nearest(omg, omg1)[1]*omg2))

    t0 = 0.
    t_final = .5
    n_div = 20
    n_inner = 10
    extra_cfg = (t0, t_final, n_div, n_inner)

    ode = NeuralIpcaODE(mnf, MidPoint, ())

    # 4. Bind a single optimizer to the joint container
    optimizer = nnx.Optimizer(alp, optax.adam(learning_rate=1e-3),
                              wrt=nnx.Param)

    # first - initial point
    gr1 = jax.grad(lambda alp: jnp.sum(ode.vector_field(0., w0, alp)**2))(alp)
    gr2 = ode.da_vector_field_adj(0., w0, alp, 2*ode.vector_field(0., w0, alp))
    # print(gr1.model.linear2.kernel)
    print_pytree(gr1)
    print_pytree(gr2)

    
    

    dlt = 1e-4
    # dalp = aMLPManifoldParameters(model, mnf)
    dalp = flax_random_like(alp, rngs.params.normal)

    i_ret = ode.integrate(alp,
                          lambda t, w, alp: (
                              jnp.sum(ode.vector_field(t, w, alp)**2),
                              2*ode.partial_x_vector_field_adj(t, x, alp, ode.vector_field(t, w, alp)),
                              ode.da_vector_field_adj(t, x, alp, 2*ode.vector_field(t, w, alp))),
                          lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                             -2*z_batch.T@(y_batch - z_batch@w),
                                             jax.tree.map(jnp.zeros_like, alp)),
                          extra_cfg)

    alp1 = flax_add(alp, dalp, 1, dlt)
    # nnx.update(alp1, jax.tree.map(lambda a, b: a+dlt*b, nnx.state(alp),
    #                              nnx.state(dalp)))

    print(ode.man.d_approx_nearest(alp.ambient_x_0(), jax.jvp(lambda alp: alp.ambient_x_0(), (alp,), (dalp,))[1])[1])
    print((ode.x_0(alp1) - ode.x_0(alp))/dlt)
    print(ode.da_x_0(alp, dalp)[1])

    i_ret1 = ode.integrate(alp1,
                           lambda t, w, alp: (
                               jnp.sum(ode.vector_field(t, w, alp)**2),
                               2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                               ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                           lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                              -2*z_batch.T@(y_batch - z_batch@w),
                                              jax.tree.map(jnp.zeros_like, alp)),
                           extra_cfg)

    print((i_ret1[-1] - i_ret[-1])/dlt)

    print(jax.jvp(lambda alp: ode.integrate(alp,
                                            lambda t, w, alp: (
                                                jnp.sum(ode.vector_field(t, w, alp)**2),
                                                2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                                ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                                            lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                               -2*z_batch.T@(y_batch - z_batch@w),
                                                               jax.tree.map(jnp.zeros_like, alp)),
                                            extra_cfg), (alp,), (dalp,)
                  )[1])
    

    print(jax.jvp(lambda alp: ode.integrate(alp,
                                            lambda t, w, alp: (
                                                jnp.sum(ode.vector_field(t, w, alp)**2),
                                                2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                                ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                                            lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                               -2*z_batch.T@(y_batch - z_batch@w),
                                                               jax.tree.map(jnp.zeros_like, alp)),
                                            extra_cfg), (alp,), (dalp,)
                  )[1])
    
    ret = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   jnp.sum(ode.vector_field(t, w, alp)**2),
                                   2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                   ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                               lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                  -2*z_batch.T@(y_batch - z_batch@w),
                                                  jax.tree.map(jnp.zeros_like, alp)),
                               extra_cfg)

    print(dot_pytree(ret[-1], dalp))
     
    h = (t_final - t0)/n_div

    print(jax.jvp(lambda alp: ode.integrate(alp,
                                            lambda t, w, alp: (
                                                jnp.sum(ode.vector_field(t, w, alp)**2),
                                                2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                                ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                                            lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                               -2*z_batch.T@(y_batch - z_batch@w),
                                                               jax.tree.map(jnp.zeros_like, alp)),
                                            (t0, t0+h, 1, n_inner)), (alp,), (dalp,)
                  )[1])

    ret1 = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   jnp.sum(ode.vector_field(t, w, alp)**2),
                                   2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                   ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                               lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                  -2*z_batch.T@(y_batch - z_batch@w),
                                                  jax.tree.map(jnp.zeros_like, alp)),
                               (t0, t0+h, 1, n_inner))

    print(dot_pytree(ret1[-1], dalp))
    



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

    Y = []

    for i in range(n_time):
        Y.append(C[:, :, i]@W[:-1, :]@W[-1, :] + sigma*rnorm(shape=n_ins))
        W, mu = self.forward_step(t, h, W0, W, mu, alp, n_inner)
        W0 = W[...]

    return jnp.stack(Y, axis=1)


def test_grassman_geodesic():
    from jmode.manifolds.grassmann import Grassmann
    from jax.scipy.linalg import expm    
    n = 5
    p = 3
    gr = Grassmann((n, p))
    key = random.PRNGKey(0)
    x, key = gr.rand_point(key)
    eta, key = gr.rand_vec(key, x)
    
    def ggeo(gr, x, eta):
        n, p = eta.shape
        e_mat = jnp.concatenate(
            [jnp.column_stack([jnp.zeros((p, p)), -eta.T@eta]),
             jnp.column_stack([jnp.eye(p), jnp.zeros((p, p))])])
        return (jnp.column_stack([x, eta]) @ expm(e_mat))[:, :p]
    
    xx = ggeo(gr, x, eta)

    def dggeo(gr, x, eta, t):
        n, p = eta.shape
        e_mat = jnp.concatenate(
            [jnp.column_stack([jnp.zeros((p, p)), -eta.T@eta]),
             jnp.column_stack([jnp.eye(p), jnp.zeros((p, p))])])
        ret0 = (jnp.column_stack([x, eta]) @ expm(t*e_mat))[:, :p]
        ret1 = (jnp.column_stack([x, eta]) @ e_mat @ expm(t*e_mat))[:, :p]
        return ret0, ret1

    print(cz(
        jax.jvp(lambda t: dggeo(gr, x, eta, t)[0], (1.,), (1.,))[1]
        - dggeo(gr, x, eta, 1.)[1]))

    xx1, dxx1 = dggeo(gr, x, eta, 1.)
    # ODE:
    print(cz(eta@(x.T@xx1) - x@(eta.T@xx1) - dxx1))

    eynp = jnp.zeros((n, p)).at[:p, :].set(jnp.eye(p))
    etanp, key = gr.rand_vec(key, eynp)
    
    x1, dx1 = dggeo(gr, eynp, etanp, 1.)
    bb = jnp.zeros((n, n)).at[:, :p].set(etanp).at[:p, :].set(-etanp.T)
    print(cz(bb@x1 - dx1))
    # does it satisfy an 

def test_consolidate():
    rngs = nnx.Rngs(42)
    key = RandomKey(0)

    rnorm = rngs.params.normal
    # rngs.params.normal

    t0 = 0
    t_final = .25 # 3 months of data
    n_train = 60
    n_out = 20
    n_time = n_train + n_out
    n_inner = 5
    h = (t_final - t0)/n_time
    sigma = 1e-1
    extra_cfg = (t0, t_final, n_time, n_inner)
    
    n_ins, n_fea = (3000, 1000)
    n_state = 50

    # n_ins, n_fea = (300, 10)
    # n_state = 3
    

    n_ins, n_fea = (300, 5)
    n_state = 3
    
    metric_pars = jnp.array([1., .5, 1])

    mnf = Factor((n_fea+1, n_state), metric_pars)
    C = rnorm(shape=(n_ins, n_fea, n_time))
    W0 = mnf.rand_point(key)
    W0a = mnf.rand_point(key)

    
    Omg = mnf.rand_ambient(key)
    q, _ = jla.qr(key.randn((n_state, n_state)))

    ode = NeuralIpcaODE(mnf, MidPoint, (W0,))
    # generate a model
    model_gen = aMLP(mnf, rngs=rngs, dtype=jnp.float64)
    alp_gen = aMLPManifoldParameters(model_gen, mnf)
    alp_gen.randomize_x_eta(rngs, W0)

    # generate data using the model
    Y = gen_Y_data(ode, t0, h, C, alp_gen, rnorm, sigma, n_inner)
    # val_gen = loss_fn(alp_gen, ode, C[:, :, n_train:], Y[:, n_train:],
    #                  (t0+h*n_train, t0+h*n_time, n_out, n_inner))
    check_gen = loss_check(alp_gen, ode, C, Y, (t0, t_final, n_train, n_out, n_inner))
    
    val_gen0 = check_gen[-1][-2]

    model = aMLP(mnf, rngs=rngs, dtype=jnp.float64)
    alp = aMLPManifoldParameters(model, mnf)
    alp.randomize_x_eta(rngs, W0a)
    
    optimizer = nnx.Optimizer(alp, optax.adam(learning_rate=1e-3),
                              wrt=nnx.Param)

    check_raw = loss_check(alp, ode, C, Y, (t0, t_final, n_train, n_out, n_inner))
    val_raw0 = check_raw[-1][-2]
    
    print(val_gen0, val_raw0)

    # train a few steps
    for i in range(50):
        loss = train_step(alp, optimizer, ode, C[:, :, :n_train], Y[:, :n_train],
                          (t0, t0+h*n_train, n_train, n_inner))
        # print(loss)
        if i % 20 == 0:
            rret = loss_check(alp, ode, C, Y, (t0, t_final, n_train, n_out, n_inner))
            ret, ret_all, ret_out = rret
            
            # val_out = loss_fn(alp, ode, C[:, :, n_train:], Y[:, n_train:],
            #                  (t0+h*n_train, t0+h*n_time, n_out, n_inner))
            print(f"Doing i={i}")
            print(f"gen={val_gen0} raw={val_raw0} loss={loss/n_train*n_out} out={ret_out[-2]} out2={ret_all[-2] - ret[-2]}")

    rret = loss_check(alp, ode, C, Y, (t0, t_final, n_train, n_out, n_inner))
    ret, ret_all, ret_out = rret

    print(f"Doing i={i}")
    print(f"gen={val_gen0} raw={val_raw0} loss={loss/n_train*n_out} out={ret_out[-2]} out2={ret_all[-2] - ret[-2]}")
            


    dalp = flax_random_like(alp, rngs.params.normal)
    dlt = 1e-5
    alp1 = flax_add(alp, dalp, 1, dlt)
            
    h = .01
    n_test = 3
    loss, grads, _ = loss_fn(alp, ode, C[:, :, :n_test], Y[:, :n_test], (t0, t0+h*n_test, n_test, n_inner))
    loss_a = loss_nograd(alp, ode, C[:, :, :n_test], Y[:, :n_test], (t0, t0+h*n_test, n_test, n_inner))
    loss_a1 = loss_nograd(alp1, ode, C[:, :, :n_test], Y[:, :n_test], (t0, t0+h*n_test, n_test, n_inner))

    print((loss_a1[0] - loss_a[0])/dlt)
    print(jax.jvp(lambda alp: loss_nograd(
        alp, ode,
        C[:, :, :n_test], Y[:, :n_test], (t0, t0+h*n_test, n_test, n_inner))[0], (alp,), (dalp,)))
    print(dot_pytree(grads, dalp))
    

    loss, grads, _ = loss_fn(alp, ode, C, Y, extra_cfg)
    loss_a = loss_nograd(alp, ode, C, Y, extra_cfg)
    loss_a1 = loss_nograd(alp1, ode, C, Y, extra_cfg)

    print((loss_a1[0] - loss_a[0])/dlt)
    print(jax.jvp(lambda alp: loss_nograd(alp, ode, C, Y, extra_cfg)[0], (alp,), (dalp,)))
    print(dot_pytree(grads, dalp))


    
    rret = loss_check(alp, ode, C, Y, (t0, t_final, n_train, n_out, n_inner))
    
    rret = loss_check(alp, ode, C[:, :, :n_train+1], Y[:, :n_train+1], (t0, t0+h*(n_train+1), n_train, 1, n_inner))

    ret, ret_all, ret_out = rret

    # final_pay_off
    print(ret_out[-3] + ret[-3], ret_all[-3])
    print(ret_out[-2] + ret[-2], ret_all[-2])
    h = (t_final - t0)/Y.shape[1]


def misc():    
    def gr_proj(x, omg):
        return omg - x@(x.T@omg)

    def test_vec():
        n1, p = ode.man.shape
        n = n1 - 1
        Inp = jnp.zeros((n, p)).at[:p, :].set(jnp.eye(p))
        vInp = jnp.zeros((n, p)).at[p:, :].set(alp.a_eta_0[...])
        x0 = ode.x_0(alp)[:-1, :]
        x1 = ret[0][:-1, :]
        eta_0 = Factor.grass_transport(Inp, x0, vInp)
        eta_1 = gr_proj(x1, eta_0@(x0.T@x1) - x0@(eta_0.T@x1))
        b1 = Factor.grass_transport(x1, Inp, eta_1)
        eta_1a = Factor.grass_transport(Inp, x1, b1)
        return eta_1, eta_1a

        

    def fcost_t(t, w, alp, Y, C, t0):
        dlt = 1e-2
        i = jnp.minimum((t-t0)//h, Y.shape[1]-1).astype(int)
        return jnp.sum((Y[:, i] - C[:, :, i]@w[:-1, :]@w[-1, :])**2) \
            + dlt*jnp.sum(ode.vector_field(t, w, alp)**2)
    
    ode_out = NeuralIpcaODE(ode.man, MidPoint, (ret[0],))
    alp_out = nnx.clone(alp)
    alp_out.a_x_0.value = jnp.zeros_like(alp_out.a_x_0[...])
    alp_out.a_eta_0.value = translate_eta(ode.x_0(alp)[:-1, :], ret[0][:-1, :], alp)
    ret_out1 = ode_out.integrate(alp_out,
                                 lambda t, w, alp: (
                                     fcost_t(t, w, alp, Y[:, n_train:], C[:, :, n_train:]),
                                    jax.grad(lambda w: fcost_t(t, w, alp, Y[:, n_train:], C[:, :, n_train:]))(w), 
                                    jax.grad(lambda alp: fcost_t(t, w, alp, Y[:, n_train:], C[:, :, n_train:]))(alp)),
                                lambda t, w, alp: (
                                    jnp.sum((Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])**2),
                                    jnp.concatenate(
                                        [- 2*C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])[:, None]@w[-1:, :],
                                         -2*(w[:-1, :].T@C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :]))[None, :]], axis=0),
                                    jax.tree.map(jnp.zeros_like, alp)),
                                (t0+n_train*h, t0+(n_train+n_out)*h, n_out, n_inner))
    

    def hproj2(self, xf, omg):
        al0, al1, al2 = self.metric_pars
        def sym(a):
            return 0.5*(a+a.T)
        
        b = xf[-1:, :]
        b2 = jnp.sum(b*b)
        x = xf[:-1, :]
        omgx = omg[:-1, :]
        omgb = omg[-1:, :]

        a = asym(x.T@omgx) + al2/(2*al1 + al2*b2)*(
            2*asym(b.T@omgb) - b.T@b@asym(x.T@omgx) - asym(x.T@omgx)@b.T@b
        )
        
        a = asym(x.T@omgx + 2*al2/(2*al1 + al2*b2)*(b.T@omgb - b.T@b@asym(x.T@omgx)))

        
        ret = jnp.concatenate([omgx - x@sym(x.T@omgx) - x@a,
                               omgb-b@a], axis=0)
        RHS0 = x.T@(omgx - x@sym(x.T@omgx) - x@a)
        RHS = (asym(x.T@omgx) - a)
        RHS = 2*al2/(2*al1 + al2*b2)*asym((- b.T@omgb + b.T@b@asym(x.T@omgx)))
        print(cz(RHS-RHS0))
        LHS = al2/al1*asym(omgb.T@b + a@b.T@b)
        LHS = al2/al1*asym(omgb.T@b
                           + (
                               asym(x.T@omgx)
                               + al2/(2*al1 + al2*b2)*(
                                   (b.T@omgb - b.T@b@asym(x.T@omgx))
                                   - omgb.T@b - asym(x.T@omgx)@b.T@b)
                           )@b.T@b)

        LHS = al2/al1*asym(omgb.T@b
                           + (
                               asym(x.T@omgx)@b.T@b
                               + al2/(2*al1 + al2*b2)*(
                                   b.T@omgb@b.T@b - b.T@b@asym(x.T@omgx)@b.T@b
                                   - omgb.T@b@b.T@b - asym(x.T@omgx)@b.T@b@b.T@b)
                           ))

        LHS = al2/al1*asym(omgb.T@b
                           + asym(x.T@omgx)@b.T@b
                           + al2/(2*al1 + al2*b2)*(b.T@omgb@b.T@b - b.T@b@asym(x.T@omgx)@b.T@b)
                           - al2*b2/(2*al1 + al2*b2)*(omgb.T@b + asym(x.T@omgx)@b.T@b)
                           )
        LHS = al2/al1*al2/(2*al1 + al2*b2)*asym(b.T@omgb@b.T@b - b.T@b@asym(x.T@omgx)@b.T@b) \
            + 2*al2/(2*al1 + al2*b2)*asym(-b.T@omgb + b.T@b@asym(x.T@omgx))
        
        print(cz(RHS - LHS))
        print(cz(asym(0*jnp.sum(omgb*b)*b.T@b - b.T@b@asym(x.T@omgx)@b.T@b)))

    hproj2(mnf, W0, Omg)
