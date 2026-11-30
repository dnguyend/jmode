"""Unconstrained ODEs with Flax NNX parameter modules."""
from jax import Array

from .flax_parametrized_ode import NeuralManifoldParameters, NeuralParametrizedODE
from .parametrized_ode import Numeric
from .unconstrained_parametrized_ode import UnconstrainedParametrizedODE


class NeuralUnconstrainedODE(UnconstrainedParametrizedODE, NeuralParametrizedODE):
    """Use Euclidean integration steps with the Flax parameter representation."""

    def name(self) -> str:
        return "NeuralUnconstrainedODE"

    def x_0(self, alp: NeuralManifoldParameters) -> Array:
        return alp.ambient_x_0(self.x_0_base)

    def vector_field(self, t: Numeric, x: Array, alp: NeuralManifoldParameters) -> Array:
        return alp.ambient_vector_field(x)

    def _adjoint_result_state(self, y_final: Array, initial_adjoint: Array) -> Array:
        """The unconstrained Flax API returns the initial cotangent in slot two."""
        return initial_adjoint
