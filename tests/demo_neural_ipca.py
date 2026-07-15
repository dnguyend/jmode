import jax
import jax.numpy as jnp
# import jax.numpy.linalg as jla
from jax import random, jvp, grad
from jax.numpy import zeros
from flax import nnx
import optax
from jmode.models.mid_point_flax import MidPoint
from jmode.utils.flax_utils import (
    flax_zeros_like, flax_update, flax_add, flax_random_like,
    dot_pytree, print_pytree)
                                           

from jmode.manifolds.grass_factor import GrassFactor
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
    y = Y[:, -1]
    c = C[:, :, -1]
    dlt = 1e-2
    
    def fcost_t(t, w, alp):
        i = jnp.maximum(t//h, Y.shape[1]-1).astype(int)
        return jnp.sum((Y[:, i] - C[:, :, i]@w[:-1, :]@w[-1, :])**2) \
            + dlt*jnp.sum(ode.vector_field(t, w, alp)**2)
    
    h = (extra_cfg[1] - extra_cfg[0])/Y.shape[1]
    ret = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   fcost_t(t, w, alp),
                                   jax.grad(lambda w: fcost_t(t, w, alp))(w), 
                                   jax.grad(lambda alp: fcost_t(t, w, alp))(alp)),
                               lambda t, w, alp: (
                                   jnp.sum((y - c@w[:-1, :]@w[-1, :])**2),
                                   jnp.concatenate(
                                       [- 2*C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])[:, None]@w[-1:, :],
                                        -2*(w[:-1, :].T@C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :]))[None, :]], axis=0),
                                   jax.tree.map(jnp.zeros_like, alp)),
                               extra_cfg)

    # t0, t_final, n_div, n_inner = extra
    return ret[4], ret[-1]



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
    metric_pars = jnp.array([1., .5, 1])

    mnf = GrassFactor((n+1, p), metric_pars)
    x, key = mnf.rand_point(key)
    B, key = grand(key, (n+1-p, p))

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

    w0, key = mnf.rand_point(key)
    print(model(w0))
    omg, key = mnf.rand_ambient(key)
    omg1, key = mnf.rand_ambient(key)
    omg2, key = mnf.rand_ambient(key)
    
    import jax.numpy.linalg as jla
    def d_approx_nearest_T_dev(self, q, dq, pp):
        """ derivative of approx_nearest
        """
        ei, ev = jla.eigh(q[:-1, :].T@q[:-1, :])
        vsig = jnp.sqrt(ei)
        # sig = ev@(vsig[:, None]*ev.T)
        isig = ev@((1/vsig)[:, None]*ev.T)
        # print(q@sig)
        m = ev.T@(q[:-1, :].T@dq[:-1, :] + dq[:-1, :].T@q[:-1, :])@ev
        dsig = ev@(m/(vsig[:, None] + vsig[None, :]))@ev.T
        # return jnp.sum(dq.at[:-1, :].set(
        #        dq[:-1, :]@isig - q[:-1, :]@isig@dsig@isig)*pp)
        MM = isig@q[:-1, :].T@pp[:-1:, ]@isig
        MM1 = isig@(q[:-1, :].T@pp[:-1:, ]+pp[:-1:, ].T@q[:-1, :])@isig
        return jnp.trace(
            dq[:-1, :].T@pp[:-1:, ]@isig) \
            - 0*jnp.trace(dsig@MM) \
            - 0*jnp.trace((q[:-1, :].T@dq[:-1, :] + dq[:-1, :].T@q[:-1, :])@(ev@((ev.T@MM@ev)/(vsig[:, None] + vsig[None, :]))@ev.T).T) \
            - jnp.trace(dq[:-1, :].T@q[:-1, :]@(ev@((ev.T@MM1@ev)/(vsig[:, None] + vsig[None, :]))@ev.T).T) \
            + jnp.trace(dq[-1:, :].T@pp[-1:, :])

    def d_approx_nearest_T(self, q, pp):
        """ derivative of approx_nearest
        """
        def sym2(a):
            return a+a.T

        ei, ev = jla.eigh(q[:-1, :].T@q[:-1, :])
        vsig = jnp.sqrt(ei)
        isig = ev@((1/vsig)[:, None]*ev.T)
        # mm = isig@sym2(q[:-1, :].T@pp[:-1:, ])@isig
        return jnp.concatenate(
            [pp[:-1:, ]@isig
             - 0*q[:-1, :]@(ev@((ev.T@isig@sym2(q[:-1, :].T@pp[:-1:, ])@isig@ev)/(vsig[:, None] + vsig[None, :]))@ev.T)
             - q[:-1, :]@(ev@((ev.T@sym2(q[:-1, :].T@pp[:-1:, ])@ev)/(vsig[:, None] * vsig[None, :])/(vsig[:, None] + vsig[None, :]))@ev.T),
             pp[-1:, :]], axis=0)

    print(jnp.sum(omg1*mnf.d_approx_nearest_T(omg, omg2)))
    print(jnp.sum(mnf.d_approx_nearest(omg, omg1)[1]*omg2))

    t0 = 0.
    t_final = .5
    n_div = 2
    n_inner = 10
    extra_cfg = (t0, t_final, n_div, n_inner)

    ode = NeuralIpcaODE(mnf, MidPoint, (w0,))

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
    dalp = flax_random_like(alp, rngs.params.normal)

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

    Y = []

    for i in range(n_time):
        Y.append(C[:, :, i]@W[:-1, :]@W[-1, :] + sigma*rnorm(shape=n_ins))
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
    metric_pars = jnp.array([1., .5, 1])

    mnf = GrassFactor((n_fea+1, n_state), metric_pars)
    C = rnorm(shape=(n_ins, n_fea, n_time))
    W0, key = mnf.rand_point(key)

    ode = NeuralIpcaODE(mnf, MidPoint, (W0,))
    # generate a model
    model_gen = aMLP(mnf, rngs=rngs, dtype=jnp.float64)    
    alp_gen = aMLPManifoldParameters(model_gen, mnf)

    # generate data using the model
    Y = gen_Y_data(ode, t0, h, C, alp_gen, rnorm, sigma, n_inner)
    # self, t0, h, C, alp, rnorm, sigma, n_inner

    print(
        jax.grad(lambda W: jnp.sum((Y[:, -1] - C[:, :, -1]@W[:-1, :]@W[-1, :])**2))(W0))
    # now fit
    # - 2*C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@W0[:-1, :]@W0[-1, :])[:, None]@W0[-1:, :]
    gg = jnp.concatenate(
        [- 2*C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@W0[:-1, :]@W0[-1, :])[:, None]@W0[-1:, :],
         -2*(W0[:-1, :].T@C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@W0[:-1, :]@W0[-1, :]))[None, :]], axis=0)
    print(cz(jax.grad(lambda W: jnp.sum((Y[:, -1] - C[:, :, -1]@W[:-1, :]@W[-1, :])**2))(W0) - gg))
    
    # not doing much
    # print(jax.grad(lambda w: jnp.sum(ode.vector_field(t0, w, alp)[:-1, :]**2))(W0))
    
    model = aMLP(mnf, rngs=rngs, dtype=jnp.float64)    
    alp = aMLPManifoldParameters(model, mnf)
    # 4. Bind a single optimizer to the joint container
    optimizer = nnx.Optimizer(alp, optax.adam(learning_rate=1e-3),
                              wrt=nnx.Param)

    ret = train_step(alp, optimizer, ode, C, Y, extra_cfg)

    dalp = flax_random_like(alp, rngs.params.normal)
    dlt = 1e-5
    alp1 = flax_add(alp, dalp, 1, dlt)
        
    i_ret = ode.integrate(alp,
                          lambda t, w, alp: (
                              jnp.sum(ode.vector_field(t, w, alp)**2),
                              2*ode.partial_x_vector_field_adjoint(t, w, alp, ode.vector_field(t, w, alp)),
                              ode.da_vector_field_adjoint(t, w, alp, 2*ode.vector_field(t, w, alp))),
                          lambda t, w, alp: (
                              jnp.sum((Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])**2),
                              jnp.concatenate(
                                  [- 2*C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])[:, None]@w[-1:, :],
                                   -2*(w[:-1, :].T@C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :]))[None, :]], axis=0),
                              jax.tree.map(jnp.zeros_like, alp)),
                          extra_cfg)

    i_ret1 = ode.integrate(alp1,
                           lambda t, w, alp: (
                              jnp.sum(ode.vector_field(t, w, alp)**2),
                              2*ode.partial_x_vector_field_adjoint(t, w, alp, ode.vector_field(t, w, alp)),
                              ode.da_vector_field_adjoint(t, w, alp, 2*ode.vector_field(t, w, alp))),
                          lambda t, w, alp: (
                              jnp.sum((Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])**2),
                              jnp.concatenate(
                                  [- 2*C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])[:, None]@w[-1:, :],
                                   -2*(w[:-1, :].T@C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :]))[None, :]], axis=0),
                              jax.tree.map(jnp.zeros_like, alp)),
                          extra_cfg)
    
    a_ret = ode.adjoint_gradient(alp,
                                 lambda t, w, alp: (
                                     jnp.sum(ode.vector_field(t, w, alp)**2),
                                     2*ode.partial_x_vector_field_adjoint(t, w, alp, ode.vector_field(t, w, alp)),
                                     ode.da_vector_field_adjoint(t, w, alp, 2*ode.vector_field(t, w, alp))),
                                 lambda t, w, alp: (
                                     jnp.sum((Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])**2),
                                     jnp.concatenate(
                                         [- 2*C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])[:, None]@w[-1:, :],
                                          -2*(w[:-1, :].T@C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :]))[None, :]], axis=0),
                                     jax.tree.map(jnp.zeros_like, alp)),
                                 extra_cfg)

    print((i_ret1[-1] - i_ret[-1])/dlt)
    print(dot_pytree(a_ret[-1], dalp))


    # now the real thing

    dlt2 = 1e-2
    
    def fcost_t(t, w, alp):
        i = jnp.maximum(t//h, Y.shape[1]-1).astype(int)
        return jnp.sum((Y[:, i] - C[:, :, i]@w[:-1, :]@w[-1, :])**2) \
            + dlt2*jnp.sum(ode.vector_field(t, w, alp)**2)
    
    rret = ode.adjoint_gradient(alp,
                                lambda t, w, alp: (
                                    fcost_t(t, w, alp),
                                    jax.grad(lambda w: fcost_t(t, w, alp))(w),
                                    jax.grad(lambda alp: fcost_t(t, w, alp))(alp)),
                                lambda t, w, alp: (
                                    jnp.sum((Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])**2),
                                    jnp.concatenate(
                                        [- 2*C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])[:, None]@w[-1:, :],
                                         -2*(w[:-1, :].T@C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :]))[None, :]], axis=0),
                                    jax.tree.map(jnp.zeros_like, alp)),
                                extra_cfg)

    
    i_rret = ode.integrate(alp,
                           lambda t, w, alp: (
                               fcost_t(t, w, alp),
                               jax.grad(lambda w: fcost_t(t, w, alp))(w),
                               jax.grad(lambda alp: fcost_t(t, w, alp))(alp)),
                           lambda t, w, alp: (
                               jnp.sum((Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])**2),
                               jnp.concatenate(
                                   [- 2*C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])[:, None]@w[-1:, :],
                                    -2*(w[:-1, :].T@C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :]))[None, :]], axis=0),
                               jax.tree.map(jnp.zeros_like, alp)),
                           extra_cfg)
    
    i_rret1 = ode.integrate(alp1,
                            lambda t, w, alp: (
                                fcost_t(t, w, alp),
                               jax.grad(lambda w: fcost_t(t, w, alp))(w),
                               jax.grad(lambda alp: fcost_t(t, w, alp))(alp)),
                            lambda t, w, alp: (
                                jnp.sum((Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])**2),
                                jnp.concatenate(
                                   [- 2*C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])[:, None]@w[-1:, :],
                                    -2*(w[:-1, :].T@C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :]))[None, :]], axis=0),
                                jax.tree.map(jnp.zeros_like, alp)),
                            extra_cfg)
   

    print((i_rret1[-1] - i_rret[-1])/dlt)
    print(dot_pytree(rret[-1], dalp))
    


    # train 1000 steps
    for i in range(1000):
        train_step(alp, optimizer, ode, C, Y, extra_cfg)

    rret2 = ode.adjoint_gradient(alp,
                                lambda t, w, alp: (
                                    fcost_t(t, w, alp),
                                    jax.grad(lambda w: fcost_t(t, w, alp))(w),
                                    jax.grad(lambda alp: fcost_t(t, w, alp))(alp)),
                                lambda t, w, alp: (
                                    jnp.sum((Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])**2),
                                    jnp.concatenate(
                                        [- 2*C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])[:, None]@w[-1:, :],
                                         -2*(w[:-1, :].T@C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :]))[None, :]], axis=0),
                                    jax.tree.map(jnp.zeros_like, alp)),
                                extra_cfg)

        
    print(dot_pytree(rret2[-1], dalp))
        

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
    metric_pars = jnp.array([1., .5, 1])

    mnf = GrassFactor((n_fea+1, n_state), metric_pars)
    C = rnorm(shape=(n_ins, n_fea, n_time))
    W0, key = mnf.rand_point(key)

    ode = NeuralIpcaODE(mnf, MidPoint, (W0,))
    # generate a model
    model_gen = aMLP(mnf, rngs=rngs, dtype=jnp.float64)    
    alp_gen = aMLPManifoldParameters(model_gen, mnf)

    # generate data using the model
    Y = gen_Y_data(ode, t0, h, C, alp_gen, rnorm, sigma, n_inner)
    # self, t0, h, C, alp, rnorm, sigma, n_inner

    print(
        jax.grad(lambda W: jnp.sum((Y[:, -1] - C[:, :, -1]@W[:-1, :]@W[-1, :])**2))(W0))
    # now fit
    # - 2*C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@W0[:-1, :]@W0[-1, :])[:, None]@W0[-1:, :]
    gg = jnp.concatenate(
        [- 2*C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@W0[:-1, :]@W0[-1, :])[:, None]@W0[-1:, :],
         -2*(W0[:-1, :].T@C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@W0[:-1, :]@W0[-1, :]))[None, :]], axis=0)
    print(cz(jax.grad(lambda W: jnp.sum((Y[:, -1] - C[:, :, -1]@W[:-1, :]@W[-1, :])**2))(W0) - gg))
    
    # not doing much
    # print(jax.grad(lambda w: jnp.sum(ode.vector_field(t0, w, alp)[:-1, :]**2))(W0))
    
    model = aMLP(mnf, rngs=rngs, dtype=jnp.float64)    
    alp = aMLPManifoldParameters(model, mnf)
    # 4. Bind a single optimizer to the joint container
    optimizer = nnx.Optimizer(alp, optax.adam(learning_rate=1e-3),
                              wrt=nnx.Param)

    ret = train_step(alp, optimizer, ode, C, Y, extra_cfg)

    dalp = flax_random_like(alp, rngs.params.normal)
    dlt = 1e-5
    alp1 = flax_add(alp, dalp, 1, dlt)
        
    # now the real thing

    dlt2 = 1e-2
    
    def fcost_t(t, w, alp):
        i = jnp.maximum(t//h, Y.shape[1]-1).astype(int)
        return jnp.sum((Y[:, i] - C[:, :, i]@w[:-1, :]@w[-1, :])**2) \
            + dlt2*jnp.sum(ode.vector_field(t, w, alp)**2)
    
    rret = ode.adjoint_gradient(alp,
                                lambda t, w, alp: (
                                    fcost_t(t, w, alp),
                                    jax.grad(lambda w: fcost_t(t, w, alp))(w),
                                    jax.grad(lambda alp: fcost_t(t, w, alp))(alp)),
                                lambda t, w, alp: (
                                    jnp.sum((Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])**2),
                                    jnp.concatenate(
                                        [- 2*C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])[:, None]@w[-1:, :],
                                         -2*(w[:-1, :].T@C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :]))[None, :]], axis=0),
                                    jax.tree.map(jnp.zeros_like, alp)),
                                extra_cfg)

    
    i_rret = ode.integrate(alp,
                           lambda t, w, alp: (
                               fcost_t(t, w, alp),
                               jax.grad(lambda w: fcost_t(t, w, alp))(w),
                               jax.grad(lambda alp: fcost_t(t, w, alp))(alp)),
                           lambda t, w, alp: (
                               jnp.sum((Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])**2),
                               jnp.concatenate(
                                   [- 2*C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])[:, None]@w[-1:, :],
                                    -2*(w[:-1, :].T@C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :]))[None, :]], axis=0),
                               jax.tree.map(jnp.zeros_like, alp)),
                           extra_cfg)
    
    i_rret1 = ode.integrate(alp1,
                            lambda t, w, alp: (
                                fcost_t(t, w, alp),
                               jax.grad(lambda w: fcost_t(t, w, alp))(w),
                               jax.grad(lambda alp: fcost_t(t, w, alp))(alp)),
                            lambda t, w, alp: (
                                jnp.sum((Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])**2),
                                jnp.concatenate(
                                   [- 2*C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :])[:, None]@w[-1:, :],
                                    -2*(w[:-1, :].T@C[:, :, -1].T@(Y[:, -1] - C[:, :, -1]@w[:-1, :]@w[-1, :]))[None, :]], axis=0),
                                jax.tree.map(jnp.zeros_like, alp)),
                            extra_cfg)
   

    print((i_rret1[-1] - i_rret[-1])/dlt)
    print(dot_pytree(rret[-1], dalp))
    


    # train 1000 steps
    for i in range(1000):
        train_step(alp, optimizer, ode, C, Y, extra_cfg)

    
