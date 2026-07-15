import jax
from jax.numpy import zeros_like
from flax import nnx
from .solver_interface import Kfunc


class MidPoint(Kfunc):
    """ defining function for the mid point
    aode is the ode in ambient coordinates
    """

    def K(self, t, h, x0, x1, alp):
        aode = self.aode
        return 0.5 * (aode.vector_field(t + h / 2, x0, alp)
                      + aode.vector_field(t + h / 2, x1, alp))

    def Kx0(self, t, h, x0, x1, alp, dx0):
        aode = self.aode
        return 0.5 * aode.dxa_vector_field(t + h / 2, x0, alp, dx0,
                                           zeros_like(alp))[1]

    def Kx1(self, t, h, x0, x1, alp, dx1):
        aode = self.aode
        return 0.5 * aode.dxa_vector_field(t + h / 2, x1, alp, dx1,
                                           zeros_like(alp))[1]

    def Kalp(self, t, h, x0, x1, alp, dalp):
        aode = self.aode
        return 0.5 * (
            aode.dxa_vector_field(t + h / 2, x0, alp, zeros_like(x0), dalp)[1]
            + aode.dxa_vector_field(t + h / 2, x1, alp, zeros_like(x1), dalp)[1])

    def Kx0_adjoint(self, t, h, x0, x1, alp, pp):
        aode = self.aode
        return aode.partial_x_vector_field_adjoint(t + h / 2, x0, alp, 0.5*pp)

    def Kx1_adjoint(self, t, h, x0, x1, alp, pp):
        aode = self.aode
        return aode.partial_x_vector_field_adjoint(t + h / 2, x1, alp, 0.5*pp)

    def Kalp_adjoint(self, t, h, x0, x1, alp, pp):
        aode = self.aode
        ret = aode.da_vector_field_adjoint(t+h/2, x0, alp, 0.5*pp)
        state1 = nnx.state(aode.da_vector_field_adjoint(t+h/2, x1, alp, 0.5*pp))
        nnx.update(ret, jax.tree.map(lambda p, g: p+g, nnx.state(ret), state1))
        return ret
