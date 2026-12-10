# Core ODE solvers

[ParametrizedODE](parametrized_ode.py) integrates parametrized ODEs on embedded
manifolds and differentiates the discrete objective. The unconstrained and Flax
NNX variants share its time-grid integration and adjoint loops.
[Quadrature](quadrature.py) supplies the node weights for path payoffs.

The [checkpointed discrete adjoint guide](checkpointed_adjoint.md) explains the
checkpoint schedule, how the reverse sweep recovers forward states and
multipliers, and the time and storage costs of replay.
