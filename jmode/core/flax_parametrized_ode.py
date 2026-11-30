"""Manifold ODEs with Flax NNX parameter modules."""
from typing import Callable, Type

from flax import nnx
from jax import Array, jit, lax
import jax.numpy as jnp
from jax.numpy import zeros

from jmode.manifolds.global_manifold import GlobalManifold
from .parametrized_ode import Numeric, ParametrizedODE, checkpoint_grid as checkpoint_grid


class NeuralManifoldParameters(nnx.Module):
    """ Template class
    """
    def __init__(self, model: nnx.Module, mnf: GlobalManifold) -> None:
        self.model = model  # Holds network parameters (v1)
        self.man = mnf
        n, p = mnf.shape
        self.a_x_0 = nnx.Param(zeros((n, p)))

    def ambient_x_0(self, x_0_base: Array) -> Array:
        return x_0_base + self.a_x_0

    def ambient_vector_field(self, x: Array) -> Array:
        return self.model(x)


class NeuralParametrizedODE(ParametrizedODE):
    """Manifold solver with an NNX initial point and vector field."""

    def __init__(self, man: GlobalManifold,
                 ambient_integrator_class: Type,
                 static_pars: list) -> None:
        super().__init__(man, ambient_integrator_class, static_pars)
        self.x_0_base = static_pars[0]
        self.tol = 1e-12

    @property
    def tol(self) -> Numeric:
        """Tolerance for the constrained forward and adjoint iterations."""
        return self.F_ymu_tol

    @tol.setter
    def tol(self, value: Numeric) -> None:
        self.F_ymu_tol = value

    def _gradient_state(self, gradient: nnx.Module) -> nnx.State:
        return nnx.state(gradient)

    def _gradient_from_state[Params: nnx.Module](self, alp: Params, state: nnx.State) -> Params:
        return nnx.merge(nnx.graphdef(alp), state, copy=True)

    @jit(static_argnums=(0,))
    def x_0(self, alp: NeuralManifoldParameters) -> Array:
        """ initial point
        """
        return self.man.approx_nearest(alp.ambient_x_0(self.x_0_base))

    @jit(static_argnums=(0,))
    def vector_field(self, t: Numeric, x: Array, alp: NeuralManifoldParameters) -> Array:
        return self.man.aff_proj(x, alp.ambient_vector_field(x))

    @jit(static_argnums=(0,))
    def forward_step(
            self, t0: Numeric, t1: Numeric,
            y0: Array, y: Array, mu: Array,
            alp: NeuralManifoldParameters,
            n_iters: int
    ) -> tuple[Array, Array]:
        man = self.man
        abi = self.ambient_integrator
        h = t1 - t0

        def cond_fn(carry: tuple[Array, Array, Array, Array]) -> Array:
            _, _, i, dy_norm = carry
            return (i < n_iters) & (dy_norm >= self.tol)

        def body_fn(carry: tuple[Array, Array, Array, Array]) -> tuple[Array, Array, Array, Array]:
            y, mu, i, _ = carry

            diff = y - man.n_func(y, mu) - y0 - h * abi.K(
                t0, h, y0, y, alp
            )
            diff1 = man.constraint(y)
            dmu = man.d_constraint(y, diff) - diff1
            dy = -diff + man.n_func(y, dmu)

            return y + dy, mu + dmu, i + 1, jnp.linalg.norm(dy)

        initial = (
            y, mu, jnp.int32(0),
            jnp.asarray(jnp.inf, dtype=y.real.dtype),
        )
        y, mu, _, _ = lax.while_loop(cond_fn, body_fn, initial)
        return y, mu
