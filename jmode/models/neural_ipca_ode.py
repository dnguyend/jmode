from __future__ import annotations
from typing import cast, Type
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import custom_jvp, jit, jvp, random, vjp, Array
from jax.typing import DTypeLike

from jax.numpy import zeros
from flax import nnx
from jmode.utils.flax_utils import flax_zeros_like
#   , flax_update, flax_add, flax_random_like,
#    dot_pytree, print_pytree)

from jmode.manifolds.factor import Factor
from jmode.core.flax_parametrized_ode import (
    NeuralParametrizedODE)

type Numeric = float | Array


@custom_jvp
def _transport_factors(block: Array) -> tuple[Array, Array]:
    """Return the polar factor R and (I + H)^-1 for the square block R H.

    The SVD supplies the forward value at a singular block. The polar JVP
    applies on the chart where the block is invertible.
    """
    left, singular_values, right_t = jla.svd(block)
    inverse_diagonal = 1 / (1 + singular_values)
    return left @ right_t, (right_t.T * inverse_diagonal) @ right_t


@_transport_factors.defjvp
def _transport_factors_jvp(primals, tangents):
    (block,), (dblock,) = primals, tangents
    left, singular_values, right_t = jla.svd(block)
    right = right_t.T
    inverse_diagonal = 1 / (1 + singular_values)
    rotation = left @ right_t
    inverse_shift = (right * inverse_diagonal) @ right_t

    # In the right singular basis, the polar equation gives
    # Omega H + H Omega = R.T dblock - dblock.T R, where Omega = R.T dR.
    projected = left.T @ dblock @ right
    omega = (projected - projected.T) / (singular_values[:, None] + singular_values[None, :])
    stretch_tangent = projected - omega * singular_values[None, :]
    inverse_tangent = right @ (
        -inverse_diagonal[:, None] * stretch_tangent * inverse_diagonal[None, :]
    ) @ right_t
    return (rotation, inverse_shift), (left @ omega @ right_t, inverse_tangent)


def _grassmann_field(frame: Array, velocity: Array, x: Array) -> Array:
    return velocity @ (frame.T @ x) - frame @ (velocity.T @ x)


class aMLPManifoldParameters(nnx.Module):
    """Bundle the fiber network, ambient initial state, and velocity coordinates.

    For a factor state of shape ``(n + 1, p)``, the two trainable coordinate
    arrays have shapes ``(n + 1, p)`` and ``(n - p, p)`` respectively.
    """
    def __init__(self, model: nnx.Module, mnf: Factor) -> None:
        self.model = model  # Holds network parameters (v1)
        self.man = mnf
        n1, p = mnf.shape
        self.a_x_0 = nnx.Param(zeros((n1, p)))
        self.a_eta_0 = nnx.Param(zeros((n1-1-p, p)))

    def randomize_x_eta(self, rngs: nnx.Rngs, x_0_base: Array) -> None:
        """Replace the initial state and velocity coordinates with random draws.

        The initial-state draw is a projected Gaussian perturbation of
        ``x_0_base``. Retraction takes place when the ODE evaluates its
        initial state.
        """
        n1, p = self.man.shape

        self.a_x_0 = nnx.Param(
            x_0_base + self.man.aff_proj(
                x_0_base,
                random.normal(rngs.params(), (n1, p))))
        self.a_eta_0 = nnx.Param(random.normal(rngs.params(), (n1-1-p, p)))

    def set_x_eta_0(self, x_0: Array, a_eta_0) -> None:
        """Replace both trainable arrays with the supplied initial coordinates."""
        n1, p = self.man.shape

        self.a_x_0 = nnx.Param(x_0)
        # self.a_eta_0 = nnx.Param(jnp.zeros(n1-1-p, p))
        self.a_eta_0 = nnx.Param(a_eta_0)

    def ambient_x_0(self) -> nnx.Param[Array]:
        """Return the ambient initial-state parameter before retraction."""
        return self.a_x_0

    def _initial_frame_and_transport(self) -> tuple[Array, Array]:
        frame = self.man.approx_nearest(self.ambient_x_0())[:-1, :]
        p = frame.shape[1]
        v = jnp.zeros(frame.shape).at[p:, :].set(self.a_eta_0)
        rotation, inverse_shift = _transport_factors(frame[:p, :])
        reference_rotation = jnp.zeros(frame.shape).at[:p, :].set(rotation)
        eta = v - (reference_rotation + frame) @ (inverse_shift @ (frame.T @ v))
        return frame, eta

    @jit
    def ambient_vector_field(self, x: Array) -> Array:
        """Evaluate the Grassmann motion and the neural fiber field."""
        frame, eta = self._initial_frame_and_transport()
        return jnp.vstack([_grassmann_field(frame, eta, x[:-1, :]), self.model(x)])

    @jit
    def dxa_ambient_vector_field(self, x: Array, dx: Array,
                                 dalp: aMLPManifoldParameters) \
            -> tuple[Array, Array, Array]:
        (frame, eta), (dframe, deta) = jvp(
            lambda alp: alp._initial_frame_and_transport(), (self,), (dalp,))
        grassmann, grassmann_dalp = jvp(
            lambda q, velocity: _grassmann_field(q, velocity, x[:-1, :]),
            (frame, eta), (dframe, deta))
        fiber, fiber_dx = jvp(self.model, (x,), (dx,))
        _, fiber_dalp = jvp(lambda alp: alp.model(x), (self,), (dalp,))
        return (jnp.vstack([grassmann, fiber]),
                jnp.vstack([_grassmann_field(frame, eta, dx[:-1, :]), fiber_dx]),
                jnp.vstack([grassmann_dalp, fiber_dalp]))


class aMLP(nnx.Module):
    """Compute the factor-coordinate field from the characteristic-space vector.

    The network takes ``X @ b`` as input. Its final output has one
    coefficient per row of the factor state. Multiplying by the full
    state converts those coefficients to a vector with ``p`` entries.
    """
    def __init__(self, mnf: Factor, *, rngs: nnx.Rngs, dtype: DTypeLike=jnp.float32) -> None:
        n1, p = mnf.shape[0], mnf.shape[1]
        self.linear1 = nnx.Linear(n1-1, p, rngs=rngs, param_dtype=dtype)
        self.linear2 = nnx.Linear(p, p, rngs=rngs, param_dtype=dtype)
        self.linear3 = nnx.Linear(p, n1, rngs=rngs, param_dtype=dtype)

    def set_zero(self):
        """Set all three dense layers' weights and biases to zero in place."""
        self.linear1.kernel[...] = jnp.zeros_like(self.linear1.kernel[...])
        self.linear1.bias[...] = jnp.zeros_like(self.linear1.bias[...])
        self.linear2.kernel[...] = jnp.zeros_like(self.linear2.kernel[...])
        self.linear2.bias[...] = jnp.zeros_like(self.linear2.bias[...])
        self.linear3.kernel[...] = jnp.zeros_like(self.linear3.kernel[...])
        self.linear3.bias[...] = jnp.zeros_like(self.linear3.bias[...])

    @jit
    def __call__(self, x: Array) -> Array:
        """Evaluate with the current network parameters."""
        return self.linear3(
            nnx.swish(self.linear2(nnx.swish(self.linear1(x[:-1, :]@x[-1, :])))))@x


class NeuralIpcaODE(NeuralParametrizedODE):
    """Model Grassmann geodesic motion and neural factor-coordinate dynamics.

    Use a :class:`~jmode.manifolds.factor.Factor` manifold and an
    :class:`aMLPManifoldParameters` module for the ODE parameters.
    """
    def __init__(self, man: Factor,
                 ambient_integrator_class: Type, static_pars: list) -> None:
        n, p = man.shape
        # super().__init__(man, ambient_integrator_class, static_pars)
        self.man: Factor = man
        self.ambient_integrator = ambient_integrator_class(self)
        self.static_pars = static_pars
        self.tol = 1e-12

    def name(self) -> str:
        return f"NeuralIpcaODE {(self.man.shape[0]-1, self.man.shape[1])}"

    @jit(static_argnums=(0,))
    def x_0(self, alp: aMLPManifoldParameters) -> Array:
        """Retract the parameter module's ambient initial state."""
        return self.man.approx_nearest(alp.ambient_x_0())

    @jit(static_argnums=(0,))
    def da_x_0(self, alp: aMLPManifoldParameters, dalp: aMLPManifoldParameters) \
            -> Array:
        return self.man.d_approx_nearest(
            alp.ambient_x_0(),
            jvp(lambda alp: alp.ambient_x_0(),
                (alp,), (dalp,))[1])

    @jit(static_argnums=(0,))
    def da_x_0_T(self, alp: aMLPManifoldParameters, b: Array) -> aMLPManifoldParameters:
        # b1 = self.man.d_approx_nearest_T(alp.ambient_x_0(self.x_0_base), b)
        # return grad(lambda alp: jnp.sum(alp.ambient_x_0(self.x_0_base)*b1))(alp)
        ret = cast(aMLPManifoldParameters, flax_zeros_like(alp))
        
        ret.a_x_0.value = self.man.d_approx_nearest_T(alp.a_x_0, b)
        return ret

    @jit(static_argnums=(0,))
    def initialize_mu(self) -> Array:
        p = self.man.shape[1]
        return zeros((p, p))

    @jit(static_argnums=(0,))
    def vector_field(self, t: Numeric, x: Array, alp: aMLPManifoldParameters) \
            -> Array:
        """Project the combined frame and fiber field horizontally."""
        return self.man.hproj(x, alp.ambient_vector_field(x))

    @jit(static_argnums=(0,))
    def dxa_vector_field(self, t: Numeric, x: Array,
                         alp: aMLPManifoldParameters,
                         dx: Array, dalp: aMLPManifoldParameters) \
            -> tuple[Array, Array, aMLPManifoldParameters]:
        ret_alp = alp.dxa_ambient_vector_field(x, dx, dalp)

        return self.man.hproj(x, ret_alp[0]), \
            self.man.d_hproj(x, dx, alp.ambient_vector_field(x)) \
            + self.man.hproj(x, ret_alp[1]), \
            self.man.hproj(x, ret_alp[2])

    @jit(static_argnums=(0,))
    def da_vector_field_adj(self, t: Numeric, x: Array,
                            alp: aMLPManifoldParameters, pp: Array) \
            -> aMLPManifoldParameters:
        # a1 = self.man.aff_proj_T(x, pp)
        # return grad(lambda alp: self.man.inner_ambient(
        #    alp.ambient_vector_field(x, self.x_0_base), a1))(alp)
        return vjp(lambda alp: self.vector_field(t, x, alp), alp)[1](pp)[0]
        
