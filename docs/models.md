# ODE models

Each model supplies the initial state and vector field for a
[manifold](manifolds.md). Choose an ambient integrator when you construct the
model, then use the [core API](core.md) to integrate it and differentiate an
objective. The model determines the layout of the state and of the parameter
argument `alp`.

## Circular linkage landing

Construct `CircularLinkageLanding` on a `TangentCircularLinkage`. Its state
has shape `(6, n)` and stacks position and velocity. Pass
`static_pars=(x_base, v_base, drift_base)`. The constructor projects the base
position and velocity and stores the third array as `drift_base`.

The optimized array `alp` has shape `(9, n)` with three row blocks.

| Block | Shape | Role |
| --- | --- | --- |
| `alp[:3]` | `(3, n)` | Constant force $F_0$ |
| `alp[3:6]` | `(3, n)` | Linear-in-time force coefficient $F_1$ |
| `alp[6:]` | `(3, n)` | Initial velocity adjustment before tangent projection |

The field uses force $F_0+tF_1$ and the masses from the manifold. It adds
the projection derivative term $D P_x[v]\,v$ to the projected acceleration
so the velocity remains tangent. The objective is supplied separately.
The paper workflow uses RK4 and Simpson quadrature and fits the parameters
to reach a target with small terminal speed. See
`examples/constrained_dynamics/ConstrainedDynamics.ipynb`.

```{eval-rst}
.. autoclass:: jmode.models.linkage_landing.CircularLinkageLanding
   :members: x_0, vector_field, da_x_0_T, dxa_vector_field
   :undoc-members:
```

## Stiefel Lyapunov exponents

`StiefelLEODEBase` turns a linear operator product `Ax(t, Q, alp)` into
an ODE for an orthonormal frame $Q$. Let $S=Q^\mathsf{T}AQ$. The method
`bfun` returns the upper triangular matrix
$B=S-\operatorname{loskew}(S)$, where `loskew` takes the strict lower
triangle minus its transpose. The frame field is $\dot Q=AQ-QB$.
The average of $B_{ii}$ over the trajectory gives the finite-time rate
for column $i$.

Both oscillator variants take `static_pars=(a, b, omega, sigma, m)`.
The physical state has length $n=2m+2$ in order `(y, u, q, v)`, with
two driver coordinates and $m$ ring positions and velocities.

| Class | State and parameters |
| --- | --- |
| {py:class}`~jmode.models.stiefel_lyapunov_ring_oscillator.StiefelLyapunovRingOscillatorODE` | Evolves the frame with the Jacobian evaluated at a fixed reference state. Call `initialize_z` before tracing the operator. The parameter is the `(m,)` damping vector. |
| {py:class}`~jmode.models.stiefel_lyapunov_ring_oscillator.StiefelLyapunovEvolvingRingOscillatorODE` | Evolves the physical state and frame together. Use `StiefelWithState((n, p), alpha)` and pass `alp=(d, x0)`. The first column of `x0` is the physical state and the remaining $p$ columns form an orthonormal frame. |

For the evolving variant, `Ax(t, x, alp)` returns the Jacobian applied to the
$p$ frame columns at the current oscillator state. The operator uses
nearest-neighbor differences on the ring. For the paper objective, use
`diag(bfun(t, x, alp))` as the path integrand and apply the weighted
positive-part sum to the time-averaged integrals via `path_reduce`. The
SLSQP scripts and presets are under `examples/lyapunov_exponents/`.

```{eval-rst}
.. autoclass:: jmode.models.stiefel_lyapunov_exponent.StiefelLEODEBase
   :members: Ax, x_0, vector_field, bfun, loskew
   :undoc-members:

.. autoclass:: jmode.models.stiefel_lyapunov_ring_oscillator.StiefelLyapunovRingOscillatorODE
   :members: initialize_z, Ax

.. autoclass:: jmode.models.stiefel_lyapunov_ring_oscillator.StiefelWithState
   :members: constraint, approx_nearest
   :undoc-members:

.. autoclass:: jmode.models.stiefel_lyapunov_ring_oscillator.StiefelLyapunovEvolvingRingOscillatorODE
   :members: x_0, rhs, Ax, vector_field, bfun
   :undoc-members:
```

## Neural IPCA

`NeuralIpcaODE` uses a `Factor((n + 1, p), metric_pars)` state with $n$
characteristics and $p$ factors. The top $n$ rows are the loading frame
$X(t)$ and the last row holds factor coordinates $b(t)^\mathsf{T}$.
The model's characteristic-space coefficient is $X(t)b(t)$.

The parameters are an `aMLPManifoldParameters` Flax NNX module with
three components.

| Component | Meaning |
| --- | --- |
| `model` | Network for the factor-coordinate field. The default `aMLP` takes $Xb$ and returns a length-$p$ vector. |
| `a_x_0` | An `(n+1, p)` ambient initial state. The frame is polar-retracted and the last row supplies $b(0)^\mathsf{T}$. |
| `a_eta_0` | An `(n-p, p)` array specifying the initial Grassmann velocity before transport. |

The initial velocity uses a chart in which the leading $p$ by $p$ block
of the initial frame is invertible for differentiation. The frame part of
the ambient field is generated from this initial frame and velocity. The
network supplies the last row and the manifold projects the combined field
horizontally. Set the initial coordinates with `set_x_eta_0`.
The notebooks and fitting routines under `examples/neural_ipca/` show
how to supply the data and callbacks.

```{eval-rst}
.. autoclass:: jmode.models.neural_ipca_ode.aMLPManifoldParameters
   :members: set_x_eta_0, randomize_x_eta, ambient_x_0, ambient_vector_field, dxa_ambient_vector_field
   :undoc-members:

.. autoclass:: jmode.models.neural_ipca_ode.aMLP
   :members: set_zero, __call__

.. autoclass:: jmode.models.neural_ipca_ode.NeuralIpcaODE
   :members: x_0, da_x_0, da_x_0_T, vector_field, dxa_vector_field, da_vector_field_adj
   :undoc-members:
```

## Small parametrized ODE demos

Each demo starts with the coordinate frame formed by stacking $I_p$ over
zeros, adds an initial displacement, and retracts the result. Its flat
`alp` concatenates the constant drift coefficients, the linear-in-time
drift coefficients, and the flattened initial displacement. For a state of
shape `(r, p)`, the displacement has $rp$ entries.

| Model | Entries per drift block | Field |
| --- | ---: | --- |
| {py:class}`~jmode.models.demo_stiefel_ode.ParametrizedStiefelODEDemo` | $2rp-1$ | Upper bidiagonal operator on the flattened frame, then tangent projection |
| {py:class}`~jmode.models.demo_factor_ode.ParametrizedFactorODEDemo` | $2rp-1$ | Upper bidiagonal operator on the flattened factor state, then tangent projection |
| {py:class}`~jmode.models.demo_grassmann_ode.ParametrizedGrassmannODEDemo` | $2r-1$ | Upper bidiagonal operator along rows, then horizontal projection |

For the Factor demo, the first two entries of `static_pars` define the
affine scale returned by `bt(t)`. Run the example gradient checks from the
repository root.

```bash
python -m tests.factor_ode_example
python -m tests.grassmann_ode_example
```

```{eval-rst}
.. autoclass:: jmode.models.demo_stiefel_ode.ParametrizedStiefelODEDemo
   :members: x_0, vector_field, da_x_0, da_x_0_T, dxa_vector_field
   :undoc-members:

.. autoclass:: jmode.models.demo_factor_ode.ParametrizedFactorODEDemo
   :members: bt, inner, x_0, vector_field, da_x_0, da_x_0_T, dxa_vector_field
   :undoc-members:

.. autoclass:: jmode.models.demo_grassmann_ode.ParametrizedGrassmannODEDemo
   :members: x_0, vector_field, da_x_0, da_x_0_T, dxa_vector_field
   :undoc-members:
```
