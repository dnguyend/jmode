# Core API reference

The ODE class supplies `x_0(alp)` and `vector_field(t, x, alp)`. The
solver passes itself to the selected ambient integrator class at
construction. The integrator supplies the increment per unit time, $K$, and
the ODE solver computes the accepted endpoint. For a constrained ODE, the
step also solves for a multiplier and enforces the manifold constraint.

## Objectives and results

Use a one-dimensional time grid `ts` with `N+1` nodes for `N` forward steps.
The right-endpoint quadrature uses the actual step widths. The other rules
assume uniform spacing. `n_inner` bounds the step and transpose iterations.

| Argument | Contract |
| --- | --- |
| `alp` | Model parameters. Gradient outputs follow the parameter structure, which may be a JAX pytree or a Flax NNX module. |
| `fg_final_pay_off(t, x, alp)` | Returns the scalar terminal value and its derivatives with respect to `x` and `alp`, in that order. |
| `fg_path_pay_off(t, x, alp)` | With the default `path_reduce=None`, returns the scalar path value and its two derivatives in the same order as the terminal callback. Pass `None` for a terminal-only objective. |
| `path_reduce` | Maps an integrated scalar or array to a scalar. When supplied, the path callback returns just the integrand and JAX computes the needed pullbacks. |

`integrate` returns `(y_final, terminal_value, path_integral, objective)`.
With `store_trajectory=True`, it returns a pair containing that tuple and
`(states, multipliers)`. Entry `j` of each trajectory array belongs to
node `j+1`, so the arrays contain the endpoints of the forward steps.

`adjoint_gradient` returns ten entries. The subscript in the table is the
Python tuple index.

| Index | Meaning |
| ---: | --- |
| 0 | Initial state. |
| 1 | Terminal state. `NeuralUnconstrainedODE` returns the initial state cotangent in this slot. |
| 2 | Terminal payoff. |
| 3 | Unreduced path integral. |
| 4 | Total scalar objective. |
| 5 | Explicit terminal-payoff derivative with respect to the parameters. |
| 6 | Explicit path-payoff derivative with respect to the parameters, including quadrature weights and any reducer pullback. |
| 7 | Parameter sensitivity accumulated through the integration steps. |
| 8 | Parameter sensitivity through the initial state. |
| 9 | Total parameter gradient, the sum of entries 5 through 8. |

In `adjoint_gradient`, `store_trajectory` selects how the forward data
are retained for the reverse sweep. Both modes return the layout above.
See [Checkpointing the discrete adjoint](checkpointing.md) for the default
checkpoint schedule and replay algorithm.

## Checking convergence

`ForwardTolerances` sets absolute infinity-norm tolerances for the
step equation and the constraint. The default for each is the greater of
$10^{-10}$ and 32 times machine epsilon for the real state dtype.
`adjoint_rtol` sets the relative tolerance of the preconditioned transpose
solve and defaults to the greater of `ode.F_ymu_tol` and four times that
machine epsilon.

For ordinary Python calls, a failed forward step raises
`StepConvergenceError` and a failed transpose solve raises
`TransposeConvergenceError`. Under JIT, use the `*_with_status` methods to
retain the failing step index and residuals. Inspect the returned status or call
its `raise_if_failed()` method after the compiled computation returns.

## Parametrized ODEs, types, and diagnostics

```{eval-rst}
.. automodule:: jmode.core.parametrized_ode
   :members:
   :undoc-members:
   :exclude-members: count, index
```

## Unconstrained ODEs

The grid-level methods share the constrained solver's payoff and adjoint
layout. They also accept the legacy settings tuple
`(t0, t_final, n_div, n_inner)` as `params`.

```{eval-rst}
.. automodule:: jmode.core.unconstrained_parametrized_ode
   :members:
   :undoc-members:
```

## Flax NNX ODEs

```{eval-rst}
.. automodule:: jmode.core.flax_parametrized_ode
   :members:
   :undoc-members:

.. automodule:: jmode.core.flax_unconstrained_parametrized_ode
   :members:
   :undoc-members:
```

## Ambient time steppers

Pass an integrator class as `ambient_integrator_class`. A new integrator
implements `K(t, h, x0, x1, alp)`. The base class provides JVPs and transpose
products with respect to either state or the parameters.

```{eval-rst}
.. automodule:: jmode.core.solver_interface
   :members:
   :undoc-members:

.. automodule:: jmode.core.euler
   :members:
   :undoc-members:

.. automodule:: jmode.core.rk4
   :members:
   :undoc-members:

.. automodule:: jmode.core.mid_point
   :members:
   :undoc-members:

.. automodule:: jmode.core.flax_mid_point
   :members:
   :undoc-members:
```

## Quadrature weights

The solver calls `integration_weights` for the uniform-grid rules. For
the right-endpoint rule on a nonuniform grid, use the solver's
`quadrature="right"` option.

```{eval-rst}
.. automodule:: jmode.core.quadrature
   :members:
   :undoc-members:
```
