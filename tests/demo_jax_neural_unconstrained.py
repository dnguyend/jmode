from functools import partial


import jax
import jax.numpy as jnp
# import jax.numpy.linalg as jla

from jax import random
from jax.numpy import zeros

import jmode.models.mid_point as jmp

from jmode.models.unconstrained_parametrized_ode import (
    UnconstrainedParametrizedODE)
from jmode.models.mid_point_flax import MidPoint


from jmode.manifolds.full_matrix import FullMatrix
from flax import nnx
import optax

jax.config.update("jax_enable_x64", True)


def dot_pytree(a, b):
    leaves_a = jax.tree_util.tree_leaves(a)
    leaves_b = jax.tree_util.tree_leaves(b)
    return sum(jnp.sum(la * lb) for la, lb in zip(leaves_a, leaves_b))


def init_linear(key, in_dim, out_dim):
    wkey, bkey = jax.random.split(key)
    # matches typical nnx.Linear default init (lecun_normal for kernel,
    # zeros for bias)
    stddev = 1.0 / jnp.sqrt(in_dim)
    stddev_o = 1.0 / jnp.sqrt(out_dim)
    w = jax.random.uniform(
        wkey, (in_dim, out_dim), minval=-stddev, maxval=stddev)
    b = jax.random.uniform(wkey, (out_dim,), minval=-stddev_o, maxval=stddev_o)
    return {"w": w, "b": b}


def apply_linear(params, x):
    return x @ params["w"] + params["b"]


def apply_linear_alp(jnalp, indx, x):
    wb, we, bb, be = indx
    return x @ jnalp[wb:we].reshape(x.shape[0], -1) + jnalp[bb:be]


def neural_network_apply(params, x):
    n, p = x.shape
    h = jax.nn.swish(apply_linear(params["linear1"], x.reshape(-1)))
    h = jax.nn.swish(apply_linear(params["linear2"], h))
    di = apply_linear(params["linear3"], h)

    out = di[:n][:, None] * x
    out = out.at[:-1, :].set(out[:-1, :] + di[n:][:, None] * x[1:, :])
    return out


def create_params(key, shape):
    n, p = shape
    k1, k2, k3, bk = jax.random.split(key, 4)
    params = {
        "linear1": init_linear(k1, n * p, p),
        "linear2": init_linear(k2, p, p),
        "linear3": init_linear(k3, p, 2 * n - 1),
    }
    return params, bk


class jaxNeuralNetwork():
    def __init__(self, mnf, *, params):
        self.man = mnf
        self.linear1 = params['linear1']
        self.linear2 = params['linear2']
        self.linear3 = params['linear3']

    def __call__(self, x):
        n, p = x.shape
        # di = self.linear3(
        #    nnx.swish(self.linear2(nnx.swish(self.linear1(x.reshape(-1))))))
        di = apply_linear(self.linear3,
                          apply_linear(
                              self.linear2,
                              apply_linear(self.linear1, x)
                          ))
                          

        ret1 = (di)[:n][:, None]*x
        return ret1.at[:-1, :].set(ret1[:-1, :] + (di)[n:][:, None]*x[1:, :])


class jaxJoinParams():
    def __init__(self, model: jaxNeuralNetwork,
                 a_x_0: jnp.ndarray,
                 mnf: FullMatrix):
        self.model = model  # Holds network parameters (v1)
        self.man = mnf
        n, p = mnf.shape
        self.a_x_0 = a_x_0

    def ambient_x_0(self, x_0_base):
        return x_0_base + self.a_x_0

    def ambient_vector_field(self, x, alp):
        n, p = x.shape
        # di = self.linear3(
        #    nnx.swish(self.linear2(nnx.swish(self.linear1(x.reshape(-1))))))
        di = apply_linear(self.linear3,
                          jax.nn.swish(
                              apply_linear(
                                  self.linear2,
                                  jax.nn.swish(apply_linear(self.linear1, x.reshape(-1))))))

        ret1 = (di)[:n][:, None]*x
        return ret1.at[:-1, :].set(ret1[:-1, :] + (di)[n:][:, None]*x[1:, :])


class jaxNNConverter():
    def __init__(self, mnf):
        self.man = mnf
        n, p = mnf.shape
        # "linear1": init_linear(k1, n * p, p),
        # "linear2": init_linear(k2, p, p),
        # "linear3": init_linear(k3, p, 2 * n - 1),

        self.lin1_w = (0, n*p*p)
        self.lin1_b = (self.lin1_w[1], self.lin1_w[1]+p)

        self.lin2_w = (self.lin1_b[1], self.lin1_b[1]+p*p)
        self.lin2_b = (self.lin2_w[1], self.lin2_w[1]+p)

        self.lin3_w = (self.lin2_b[1], self.lin2_b[1]+p*(2*n-1))
        self.lin3_b = (self.lin3_w[1], self.lin3_w[1]+2*n-1)

        self.a_x_0 = (self.lin3_b[1], self.lin3_b[1]+n*p)

    def convert_alp(self, alp):
        return jnp.concatenate(
            [alp.model.linear1.kernel.get_value().reshape(-1),
             alp.model.linear1.bias.get_value(),
             alp.model.linear2.kernel.get_value().reshape(-1),
             alp.model.linear2.bias.get_value(),
             alp.model.linear3.kernel.get_value().reshape(-1),
             alp.model.linear3.bias.get_value(),
             alp.a_x_0.get_value().reshape(-1)], axis=0)

    def ambient_x_0(self, x_0_base, jnalp):
        return x_0_base + jnalp[self.a_x_0[0]:self.a_x_0[1]].reshape(x_0_base.shape)

    def ambient_vector_field(self, x, jnalp):
        n, p = x.shape
        # di = self.linear3(
        #    nnx.swish(self.linear2(nnx.swish(self.linear1(x.reshape(-1))))))
        di = apply_linear_alp(jnalp, (*self.lin3_w, *self.lin3_b),
                              jax.nn.swish(
                                  apply_linear_alp(
                                      jnalp, (*self.lin2_w, *self.lin2_b),
                                      jax.nn.swish(apply_linear_alp(
                                          jnalp, (*self.lin1_w, *self.lin1_b),
                                          x.reshape(-1))))))

        ret1 = (di)[:n][:, None]*x
        return ret1.at[:-1, :].set(ret1[:-1, :] + (di)[n:][:, None]*x[1:, :])
    

    def ambient_vector_field_(self, x, jnalp):
        n, p = x.shape
        # di = self.linear3(
        #    nnx.swish(self.linear2(nnx.swish(self.linear1(x.reshape(-1))))))
        di = apply_linear_alp(jnalp, (*self.lin3_w, *self.lin3_b),
                              apply_linear_alp(
                                  jnalp, (*self.lin2_w, *self.lin2_b),
                                  apply_linear_alp(
                                      jnalp, (*self.lin1_w, *self.lin1_b),
                                      x.reshape(-1))))

        ret1 = (di)[:n][:, None]*x
        return ret1.at[:-1, :].set(ret1[:-1, :] + (di)[n:][:, None]*x[1:, :])
    


class NeuralUnconstrainedODE(UnconstrainedParametrizedODE):
    """
    """
    def __init__(self, man, ambient_integrator_class, static_pars):
        n, p = man.shape
        super().__init__(man, ambient_integrator_class, static_pars)
        self.x_base_0 = static_pars[0]

    def name(self):
        return "NeuralUnconstrainedODE"

    def x_0(self, alp):
        """ i1nitial point
        """
        return alp.ambient_x_0(self.x_base_0)

    def vector_field(self, t, x, alp):
        return alp.ambient_vector_field(x)

    def da_x_0(self, alp, dalp):
        return jax.jvp(lambda alp: self.x_0(alp), (alp,), dalp)[1]

    def adjoint_gradient(self, alp,
                         fg_path_pay_off,
                         fg_final_pay_off,
                         params):
        abi = self.ambient_integrator
        t0, t_final, n_div, n_inner = params
        h = t_final / n_div
        y0 = self.x_0(alp)
        y = y0.copy()

        t = t0
        for _ in range(n_div):
            y = self.forward_step(t, h, y0, y, alp, n_inner)
            y0 = y.copy()
            t += h

        f_final, egf_x, egf_alp0 = fg_final_pay_off(t, y, alp)
        a_i = egf_x
        path_sum = 0
        g_path_sum_a = jax.tree.map(jnp.zeros_like, alp)
        g_phi_a = jax.tree.map(jnp.zeros_like, alp)

        for i in range(n_div):
            y0 = self.backward_step(t, h, y0, y, alp, n_inner)

            if fg_path_pay_off:
                # _, _, gvfa = self.dxa_vector_field_adjoint(t, y, alp, a_i)
                f_path, eg_path_x, eg_path_a = fg_path_pay_off(t, y, alp)
                nnx.update(g_path_sum_a,
                           jax.tree.map(lambda p, g: p+h*g,
                                        nnx.state(g_path_sum_a),
                                        nnx.state(eg_path_a)))
                path_sum += f_path*h

                a_hat = self.solve_F_ymu_adjoint(
                    t, h, y0, y, alp, n_inner,
                    a_i + eg_path_x*h)
                a_i = a_hat + h*abi.Kx0_adjoint(t-h, h, y0, y, alp, a_hat)
                # g_phi_a += h*abi.Kalp_adjoint(t-h, h, y0, y, alp, a_hat)
                nnx.update(g_phi_a,
                           jax.tree.map(lambda p, g: p+h*g,
                                        nnx.state(g_phi_a),
                                        nnx.state(
                                            abi.Kalp_adjoint(t-h, h, y0, y, alp, a_hat)
                                        )))
                
            else:
                a_hat = self.solve_F_ymu_adjoint(
                    t, h, y0, y, alp, n_inner, a_i)
                a_i = a_hat + h*abi.Kx0_adjoint(t-h, h, y0, y, alp, a_hat)
                # g_phi_a += h*abi.Kalp_adjoint(t-h, h, y0, y, alp, a_hat)
                nnx.update(g_phi_a,
                           jax.tree.map(lambda p, g: p+h*g,
                                        nnx.state(g_phi_a),
                                        nnx.state(
                                            abi.Kalp_adjoint(t-h, h, y0, y, alp, a_hat)
                                        )))                

            y = y0.copy()
            t -= h
        egf_alp_tot = jax.tree.map(jnp.zeros_like, alp)
        nnx.update(
            egf_alp_tot,
            jax.tree.map(lambda p1, p2, p3, p4: p1+p2+p3+p4,
                         nnx.state(egf_alp0), nnx.state(g_path_sum_a),
                         nnx.state(g_phi_a), nnx.state(self.da_x_0_T(alp, a_i))))
        
        return y, a_i, f_final, path_sum, f_final+path_sum, egf_alp0, \
            g_path_sum_a, g_phi_a, self.da_x_0_T(alp, a_i), egf_alp_tot


class jaxNeuralUnconstrainedODE(UnconstrainedParametrizedODE):
    """
    """
    def __init__(self, man, ambient_integrator_class, static_pars):
        n, p = man.shape
        super().__init__(man, ambient_integrator_class, static_pars)
        self.x_base_0 = static_pars[0]
        self.converter = jaxNNConverter(man)

    def name(self):
        return "NeuralUnconstrainedODE"

    def x_0(self, jnalp):
        """ i1nitial point
        """
        return self.converter.ambient_x_0(self.x_base_0, jnalp)

    def vector_field(self, t, x, jnalp):
        return self.converter.ambient_vector_field(x, jnalp)

    def da_x_0(self, jnalp, djnalp):
        return jax.jvp(lambda jnalp: self.x_0(jnalp), (jnalp,), djnalp)[1]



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

    def show_params(self):
        ret = {'a_x_0': self.a_x_0.get_value()}
        
        ret['linear1'] = {'w': self.model.linear1.kernel.get_value(),
                          'b': self.model.linear1.bias.get_value()}

        ret['linear2'] = {'w': self.model.linear2.kernel.get_value(),
                          'b': self.model.linear2.bias.get_value()}
        ret['linear3'] = {'w': self.model.linear3.kernel.get_value(),
                          'b': self.model.linear3.bias.get_value()}
        return ret
    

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
                                   2*ode.partial_x_vector_field_adjoint(t, w, alp, ode.vector_field(t, w, alp)),
                                   ode.da_vector_field_adjoint(t, w, alp, ode.vector_field(t, w, alp))),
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
    key = random.PRNGKey(0)

    n = 5
    p = 3

    mnf = FullMatrix((n, p))
    x, key = mnf.rand_point(key)
    omg, key = mnf.rand_ambient(key)

    model = NeuralNetwork(mnf, rngs=rngs)
    alp = JoinParams(model, mnf)

    w0, key = mnf.rand_point(key)
    print(model(w0))

    ww, key = mnf.rand_point(key)
    

    def cz(a):
        return jnp.max(jnp.abs(a))
    
    nn_params = alp.show_params()
    jmodel = jaxNeuralNetwork(mnf=mnf, params=nn_params)
    jalp = jaxJoinParams(jmodel, nn_params['a_x_0'], mnf)
    jnc = jaxNNConverter(mnf)
    jnalp = jnc.convert_alp(alp)
    
    print(alp.ambient_x_0(w0) - jnc.ambient_x_0(w0, jnalp))
    print(
        alp.ambient_vector_field(w0) - jnc.ambient_vector_field(w0, jnalp))

    # W0 = ipca_fit(problem.mnf, Z, Y)
    # problem.ode.set_x0_base(W0)
    ode = NeuralUnconstrainedODE(mnf, MidPoint, (w0,))
    jode = jaxNeuralUnconstrainedODE(mnf, jmp.MidPoint, (w0,))

    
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
    gr2 = ode.da_vector_field_adjoint(0., w0, alp, 2*ode.vector_field(0., w0, alp))
    print(gr1.model.linear2.kernel)

    print(cz(jode.da_vector_field_adjoint(0., w0, jnalp, 2*jode.vector_field(0., w0, jnalp)) - jnc.convert_alp(gr2)))
    
    dlt = 1e-4
    dalp = JoinParams(model, mnf)
    
    djnalp = jnc.convert_alp(dalp)

    """
    t0 = 0.
    t_final = .01
    n_div = 1
    n_inner = 10
    extra_cfg = (t0, t_final, n_div, n_inner)
    """

    i_ret = ode.integrate(alp,
                          lambda t, w, alp: (
                              jnp.sum(ode.vector_field(t, w, alp)**2),
                              2*ode.partial_x_vector_field_adjoint(t, x, alp, ode.vector_field(t, w, alp)),
                              ode.da_vector_field_adjoint(t, x, alp, ode.vector_field(t, w, alp))),
                          lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                             -2*z_batch.T@(y_batch - z_batch@w),
                                             jax.tree.map(jnp.zeros_like, alp)),
                          extra_cfg)

    ji_ret = jode.integrate(
        jnalp,
        lambda t, w, jnalp: (
            jnp.sum(jode.vector_field(t, w, jnalp)**2),
            2*jode.partial_x_vector_field_adjoint(t, x, jnalp, jode.vector_field(t, w, jnalp)),
            jode.da_vector_field_adjoint(t, x, jnalp, jode.vector_field(t, w, jnalp))),
        lambda t, w, jnalp: (jnp.sum((y_batch - z_batch@w)**2),
                             -2*z_batch.T@(y_batch - z_batch@w),
                             jnp.zeros_like(jnalp)),
        extra_cfg)

    for i in range(len(i_ret)):
        print(cz(i_ret[i] - ji_ret[i]))

    

    alp1 = zeros_like_module(alp)
    nnx.update(alp1, jax.tree.map(lambda a, b: a+dlt*b, nnx.state(alp),
                                  nnx.state(dalp)))

    i_ret1 = ode.integrate(alp1,
                           lambda t, w, alp: (
                               jnp.sum(ode.vector_field(t, w, alp)**2),
                               2*ode.partial_x_vector_field_adjoint(t, x, alp, ode.vector_field(t, w, alp)),
                               ode.da_vector_field_adjoint(t, x, alp, ode.vector_field(t, w, alp))),
                           lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                              -2*z_batch.T@(y_batch - z_batch@w),
                                              jax.tree.map(jnp.zeros_like, alp)),
                           extra_cfg)

    print((i_ret1[-1] - i_ret[-1])/dlt)

    jnalp1 = jnalp + dlt*djnalp

    ji_ret1 = jode.integrate(
        jnalp1,
        lambda t, w, jnalp: (
            jnp.sum(jode.vector_field(t, w, jnalp)**2),
            2*jode.partial_x_vector_field_adjoint(t, w, jnalp, jode.vector_field(t, w, jnalp)),
            2*jode.da_vector_field_adjoint(t, w, jnalp, jode.vector_field(t, w, jnalp))),
        lambda t, w, jnalp: (jnp.sum((y_batch - z_batch@w)**2),
                             -2*z_batch.T@(y_batch - z_batch@w),
                             jnp.zeros_like(jnalp)),
        extra_cfg)

    print((ji_ret1[-1] - ji_ret[-1])/dlt)


    
    jj = jax.jvp(
        lambda jnalp: jode.integrate(
            jnalp,
        lambda t, w, jnalp: (
            jnp.sum(jode.vector_field(t, w, jnalp)**2),
            2*jode.partial_x_vector_field_adjoint(t, w, jnalp, jode.vector_field(t, w, jnalp)),
            2*jode.da_vector_field_adjoint(t, w, jnalp, jode.vector_field(t, w, jnalp))),
        lambda t, w, jnalp: (jnp.sum((y_batch - z_batch@w)**2),
                             -2*z_batch.T@(y_batch - z_batch@w),
                             jnp.zeros_like(jnalp)),
        extra_cfg), (jnalp,), (djnalp,))[1]

    print(jj)
    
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

    aj_ret = jode.adjoint_gradient(
        jnalp,
        lambda t, w, jnalp: (
            jnp.sum(jode.vector_field(t, w, jnalp)**2),
            2*jode.partial_x_vector_field_adjoint(t, w, jnalp, jode.vector_field(t, w, jnalp)),
            2*jode.da_vector_field_adjoint(t, w, jnalp, jode.vector_field(t, w, jnalp))),
        lambda t, w, jnalp: (jnp.sum((y_batch - z_batch@w)**2),
                             -2*z_batch.T@(y_batch - z_batch@w),
                             jnp.zeros_like(jnalp)),
        extra_cfg)

    
    # in this test, the a_x_0 component of dalp is zero. So just the alpha in between.
    print(aj_ret[5].dot(djnalp))  # egf_alp0
    print(aj_ret[6].dot(djnalp))  # g_path_sum_a
    print(aj_ret[7].dot(djnalp))  # g_phi_a
    print(aj_ret[8].dot(djnalp))  # self.da_x_0_T(alp, a_i). zero because a_x_0 is zero
    print(aj_ret[9].dot(djnalp))  # egf_alp_tot

    # print(jode.da_x_0_T(jnalp, aj_ret[1]))


def extra_tests():    
    h = t_final / n_div
    y0 = w0.copy()
    ymu = jode.forward_step(t0, h, w0, y0, jnalp, n_inner)
    xs0 = jode.backward_step(t0+h, h, ymu.copy(), ymu, jnalp, n_inner)
    print(xs0 - w0)
    
    
    dymu, key = mnf.rand_ambient(key)

    # the forward step satisfies
    # jode.F_ymu(        t0, h, y0, ymu,        jnalp, n_inner, dymu)[0] = 0
    
    rhs = jax.jvp(lambda ymu: jode.F_ymu(
        t0, h, y0, ymu,
        jnalp, n_inner, dymu)[0], (ymu,), (dymu,))[1]
    
    dret1 = jode.F_ymu(t0, h, y0, ymu, jnalp, n_inner, dymu)
    print(cz(dret1[1] - rhs))

    dymu2, key = mnf.rand_ambient(key)

    # print(jnp.sum(kpp_inv(stf_ode, ymu, alp, dymu)*dymu2))
    # stf_ode.man.kpp_inv_adj(ymu[:n, :], ymu[n:, :], alp, dymu2[:n, :], dymu2[n:, :])
    # print(jnp.sum(*dymu))

    # may be problematic: remember to use t0+h instead of t0.
    dymu_s2 = jode.solve_F_ymu_adjoint(
        t0+h, h, y0, ymu, jnalp, n_inner, dymu2)
    
    print(jnp.sum(dymu_s2*rhs))

    print(jnp.sum(
        jode.solve_F_ymu_adjoint(t0+h, h, y0,
                                 ymu,
                                 jnalp, n_inner, dymu2) *
        jode.F_ymu(t0, h, y0, ymu,
                   jnalp, n_inner, dymu)[1]))

    print(jax.jvp(lambda alp: jnp.sum(jode.forward_step(t0, h, w0, y0, alp, n_inner)*dymu),
                  (jnalp,), (djnalp,)))

                                               
    
    


def jk():    
    ret2 = loss_fn(alp, ode, z_batch, y_batch, extra_cfg)

    ret2a = loss_fn(
        alp, ode, z_batch, y_batch, extra_cfg)
    
    
    train_step(alp, optimizer, ode, z_batch, y_batch, extra_cfg)




    # --- Compute the dot product <grad, direction> ---

    
    # directional_derivative = dot_pytree(gr1, direction)
    # print("grad · direction =", directional_derivative)    
    dir_der = nnx.jvp(lambda alp: loss_fn(alp, ode, z_batch, y_batch, extra_cfg)[0],
                      (alp,), (dalp,))[1]
                      
    def integrate_a(self, alp, dalp, params):
        # version with no fg_path_pay_off
        abi = self.ambient_integrator

        def fg_path_pay_off(t, w, jnalp):
            return jnp.sum(self.vector_field(t, w, jnalp)**2), \
                2*self.partial_x_vector_field_adjoint(t, w, jnalp, self.vector_field(t, w, jnalp)), \
                2*self.da_vector_field_adjoint(t, w, jnalp, self.vector_field(t, w, jnalp))

        def fg_final_pay_off(t, w, jnalp):
            return jnp.sum((y_batch - z_batch@w)**2), \
                -2*z_batch.T@(y_batch - z_batch@w), \
                jnp.zeros_like(jnalp)
        
        t0, t_final, n_div, n_inner = params
        h = t_final / n_div
        y0 = self.x_0(alp)
        y = y0.copy()

        t = t0
        path_sum = 0

        y, dy_dalp = jax.jvp(lambda alp: self.forward_step(t, h, y0, y, alp, n_inner),
                             (alp,), (dalp,))

        f_path, g1, g2 = fg_path_pay_off(t+h, y, alp)
        path_sum += f_path*h
        d_path_sum = h*(jnp.sum(g1*dy_dalp) + jnp.sum(g2*dalp))

        t += h
        
        f_final, f1, f2 = fg_final_pay_off(t, y, alp)
        d_final = jnp.sum(f1*dy_dalp) + jnp.sum(f2*dalp)
        # print(d_path_sum, d_final, d_path_sum+d_final)
        ss = h*(jnp.sum(g1*dy_dalp) + jnp.sum(g2*dalp)) \
            + jnp.sum(f1*dy_dalp) + jnp.sum(f2*dalp)
        ss = jnp.sum((f1+h*g1)*dy_dalp) + h*jnp.sum(g2*dalp) \
            + jnp.sum(f2*dalp)
        
        print(h*jnp.sum(g2*dalp), jnp.sum((f1+h*g1)*dy_dalp), ss)

        # backward
        a_i = f1
        path_sum = 0
        g_path_sum_a = jnp.zeros_like(alp)
        g_phi_a = 0
        g_path_sum_a += g2*h
        a_hat = self.solve_F_ymu_adjoint(
            t, h, y0, y, alp, n_inner,
            a_i + g1*h)[0]
        a_i = a_hat + h*abi.Kx0_adjoint(t-h, h, y0, y, alp, a_hat)
        g_phi_a += h*abi.Kalp_adjoint(t-h, h, y0, y, alp, a_hat)
        g_phi_a = h*abi.Kalp_adjoint(t-h, h, y0, y, alp,
                                     self.solve_F_ymu_adjoint(
                                         t, h, y0, y, alp, n_inner,
                                         f1 + g1*h))
        
        # print(f2.dot(dalp)) is zero in this case
        print(g_path_sum_a.dot(dalp), g_phi_a.dot(dalp),
              g_path_sum_a.dot(dalp) + g_phi_a.dot(dalp))
        # print(a_i)
        # print(self.da_x_0_T(alp, a_i))
        # print(jax.jvp(lambda alp: (self.x_0(alp)*a_i), (alp,), (dalp,)))
        
        return y, f_final, path_sum, f_final+path_sum
    
    ji_ret_a = integrate_a(jode, jnalp, djnalp, extra_cfg)
    for i in range(len(ji_ret)):
        print(cz(ji_ret_a[i] - ji_ret[i]))
    
    def jax_adjoint_gradient(self, alp,
                             fg_path_pay_off,
                             fg_final_pay_off,
                             params):
        abi = self.ambient_integrator
        t0, t_final, n_div, n_inner = params
        h = t_final / n_div
        y0 = self.x_0(alp)
        y = y0.copy()

        t = t0
        for _ in range(n_div):
            y = self.forward_step(t, h, y0, y, alp, n_inner)
            y0 = y.copy()
            t += h

        f_final, egf_x, egf_alp0 = fg_final_pay_off(t, y, alp)
        a_i = egf_x
        path_sum = 0
        g_path_sum_a = jnp.zeros_like(alp)
        g_phi_a = 0

        y0 = self.backward_step(t, h, y0, y, alp, n_inner)

        if fg_path_pay_off:
            # _, _, gvfa = self.dxa_vector_field_adjoint(t, y, alp, a_i)
            f_path, eg_path_x, eg_path_a = fg_path_pay_off(t, y, alp)
            g_path_sum_a += eg_path_a*h
            path_sum += f_path*h

            # g_path_sum_x += eg_path_x*h
            # a_i = a_i+ eg_path_x*h
            a_hat = self.solve_F_ymu_adjoint(
                t, h, y0, y, alp, n_inner,
                a_i + eg_path_x*h)
            a_i = a_hat + h*abi.Kx0_adjoint(t-h, h, y0, y, alp, a_hat)
            g_phi_a += h*abi.Kalp_adjoint(t-h, h, y0, y, alp, a_hat)
        else:
            a_hat = self.solve_F_ymu_adjoint(
                t, h, y0, y, alp, n_inner, a_i)
            a_i = a_hat + h*abi.Kx0_adjoint(t-h, h, y0, y, alp, a_hat)
            g_phi_a += h*abi.Kalp_adjoint(t-h, h, y0, y, alp, a_hat)

        y = y0.copy()
        t -= h
        egf_alp_tot = egf_alp0 + g_path_sum_a + g_phi_a \
            + self.da_x_0_T(alp, a_i)
        return y, a_i, f_final, path_sum, f_final+path_sum, egf_alp0, \
            g_path_sum_a, g_phi_a, self.da_x_0_T(alp, a_i), egf_alp_tot
    

    aj_ret = jax_adjoint_gradient(
        jode,
        jnalp,
        lambda t, w, jnalp: (
            jnp.sum(jode.vector_field(t, w, jnalp)**2),
            2*jode.partial_x_vector_field_adjoint(t, w, jnalp, jode.vector_field(t, w, jnalp)),
            2*jode.da_vector_field_adjoint(t, w, jnalp, jode.vector_field(t, w, jnalp))),
        lambda t, w, jnalp: (jnp.sum((y_batch - z_batch@w)**2),
                             -2*z_batch.T@(y_batch - z_batch@w),
                             jnp.zeros_like(jnalp)),
        extra_cfg)
