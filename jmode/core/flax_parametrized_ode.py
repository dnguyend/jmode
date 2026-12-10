"""Manifold ODEs with Flax NNX parameter modules."""
from typing import Callable, Type

from flax import nnx
from jax import Array, jit, lax
import jax.numpy as jnp
from jax.numpy import zeros

from jmode.manifolds.global_manifold import GlobalManifold
from .parametrized_ode import Numeric, ParametrizedODE, checkpoint_grid as checkpoint_grid


class NeuralManifoldParameters(nnx.Module):
    """Parameters for a Flax NNX vector field and initial-state displacement.

    ``model`` maps a state to an ambient vector field. ``mnf`` supplies
    the state shape ``(n, p)``, used to initialize the trainable displacement
    ``a_x_0`` to zero.
    """
    def __init__(self, model: nnx.Module, mnf: GlobalManifold) -> None:
        self.model = model  # Holds network parameters (v1)
        self.man = mnf
        n, p = mnf.shape
        self.a_x_0 = nnx.Param(zeros((n, p)))

    def ambient_x_0(self, x_0_base: Array) -> Array:
        """Add the trainable displacement to the supplied base state."""
        return x_0_base + self.a_x_0

    def ambient_vector_field(self, x: Array) -> Array:
        """Evaluate the model on ``x`` in ambient coordinates."""
        return self.model(x)


class NeuralParametrizedODE(ParametrizedODE):
    """Manifold solver with an NNX initial point and vector field.

    The first entry of ``static_pars`` is the base initial state. Supply an
    NNX parameter module implementing ``ambient_x_0`` and
    ``ambient_vector_field``. Parameter gradients are returned as modules
    with the parameter graph and accumulated numerical state.
    """

    #: Absolute norm of the state update used to stop the forward iteration.
    forward_update_tol = 1e-12

    def __init__(self, man: GlobalManifold,
                 ambient_integrator_class: Type,
                 static_pars: list) -> None:
        super().__init__(man, ambient_integrator_class, static_pars)
        self.x_0_base = static_pars[0]
        self.tol = 1e-12

    @property
    def tol(self) -> Numeric:
        """Legacy alias for the relative transpose solve tolerance."""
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
        """Map the module's ambient initial state to the manifold."""
        return self.man.approx_nearest(alp.ambient_x_0(self.x_0_base))

    @jit(static_argnums=(0,))
    def vector_field(self, t: Numeric, x: Array, alp: NeuralManifoldParameters) -> Array:
        """Evaluate the module's field and apply the manifold's affine projector."""
        return self.man.aff_proj(x, alp.ambient_vector_field(x))

    def _advance(
            self, t0: Numeric, t1: Numeric,
            y0: Array, y: Array, mu: Array,
            alp: NeuralManifoldParameters,
            n_inner: int | Array,
    ) -> tuple[Array, Array, Array]:
        h = t1 - t0

        def cond_fn(carry: tuple[Array, Array, Array, Array]) -> Array:
            _, _, i, dy_norm = carry
            return (i < n_inner) & (dy_norm >= self.forward_update_tol)

        def body_fn(carry: tuple[Array, Array, Array, Array]) -> tuple[Array, Array, Array, Array]:
            y, mu, i, _ = carry
            dy, dmu = self._forward_update(t0, h, y0, y, mu, alp)
            return y + dy, mu + dmu, i + 1, jnp.linalg.norm(dy)

        initial = (
            y, mu, jnp.int32(0),
            jnp.asarray(jnp.inf, dtype=y.real.dtype),
        )
        y, mu, iterations, _ = lax.while_loop(cond_fn, body_fn, initial)
        return y, mu, iterations
