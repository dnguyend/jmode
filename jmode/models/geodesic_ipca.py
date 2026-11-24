import jax.numpy as jnp
from jax import jit

from jmode.core.parametrized_ode import ParametrizedODE


class FactorGeodesicODE(ParametrizedODE):
    """
    Base setup for several problems
    Include: initial velocity
    Force constant force.
    """
    def __init__(self, man, ambient_integrator, static_pars):
        n, _ = man.shape
        super().__init__(man, ambient_integrator, static_pars)
        # self.x_0_base = man.approx_nearest(static_pars[0])

    def name(self):
        return "FactorGeodesicODE"

    def _split_alpha(self, alp):
        """ alp is of size 2*n*p
        """
        n1, p = self.man.shape
        a_x_0, a_eta_0 = alp[:n1*p], alp[n1*p:]
        return a_x_0.reshape(n1, p), a_eta_0.reshape(n1, p)

    @jit(static_argnums=(0,))
    def x_0(self, alp):
        """ initial point
        """
        a_x_0, _ = self._split_alpha(alp)
        return self.man.approx_nearest(a_x_0)

    @jit(static_argnums=(0,))
    def vector_field(self, t, xf, alp):
        # alf = self.man.metric
        a_x_0, a_eta_0 = self._split_alpha(alp)
        xf0 = self.x_0(alp)
        etaf0 = self.man.hproj(xf0, a_eta_0)
        alp0, alp1, alp2 = self.man.metric_pars
        alf = alp1/alp0
        x = xf[:-1, :]

        x0 = xf0[:-1, :]
        eta0 = etaf0[:-1, :]
        etab0 = etaf0[-1, :]

        return self.man.hproj(
            xf,
            jnp.vstack(
                [(2*(alf-1)*x0@x0.T@eta0@x0.T + eta0@x0.T - x0@eta0.T)@x
                 + (1-2*alf)*x@x0.T@eta0,
                 etab0]))
