# Integrate an ODE and differentiate its objective

The example solves $\dot x=\alpha x$ with $x(0)=1$ and differentiates
$J(\alpha)=x(1)$. Define the initial state and vector field, choose an
ambient time stepper, and provide the terminal payoff and its derivatives.

```python
import jax
import jax.numpy as jnp

from jmode.core.rk4 import RK4
from jmode.core.unconstrained_parametrized_ode import UnconstrainedParametrizedODE

jax.config.update("jax_enable_x64", True)


class ScalarODE(UnconstrainedParametrizedODE):
    def x_0(self, alp):
        return jnp.ones((1,), dtype=alp.dtype)

    def vector_field(self, t, x, alp):
        return alp * x


def terminal_payoff(t, x, alp):
    return x[0], jnp.ones_like(x), jnp.zeros_like(alp)


ode = ScalarODE(man=None, ambient_integrator_class=RK4, static_pars=[])
alp = jnp.asarray(0.2)
ts = jnp.linspace(0.0, 1.0, 65)
args = (alp, None, terminal_payoff, ts, 4)

_, _, _, objective = ode.integrate(*args)
adjoint = ode.adjoint_gradient(*args)
print("Objective", float(objective))
print("Gradient", float(adjoint[-1]))
```

Both values are approximately $e^{0.2}=1.2214$. The adjoint returns the
gradient of the chosen discrete Runge–Kutta problem.

## Add a path payoff

A scalar payoff callback returns `(value, state_gradient, parameter_gradient)`
at each node. Supply it in the second argument of `integrate` and
`adjoint_gradient`. The integrator accumulates its value with the quadrature
weights, and the adjoint uses the same weights for the derivative contributions.
When the objective depends on several path integrals together, return the vector
of integrands and supply a scalar `path_reduce` to both methods.

```python
def path_integrands(t, x, alp):
    return jnp.stack((x[0], x[0] ** 2))


def path_reduce(integrals):
    return integrals[0] + 0.1 * integrals[1] ** 2


args = (alp, path_integrands, terminal_payoff, ts, 4, "simpson")
result = ode.adjoint_gradient(*args, path_reduce=path_reduce)
print("Path integrals", result[3])
print("Total objective", float(result[4]))
```

See the [core API reference](core.md) for the callback contracts, result
layouts, and convergence diagnostics, and the [checkpointing guide](checkpointing.md)
for how the adjoint manages its forward trajectory.
