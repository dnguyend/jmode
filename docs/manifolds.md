# Manifolds

A JMODE manifold tells the integrator how to represent a feasible state in
ambient coordinates. It supplies the equations that define the constraints,
the operations that correct a step, and their derivatives for the discrete
adjoint. See the [core API](core.md) for how the solver uses those operations.

| Manifold | State layout | Feasibility condition |
| --- | --- | --- |
| {py:class}`~jmode.manifolds.stiefel.Stiefel` | An `(n, p)` frame $X$ | $X^\mathsf{T} X=I_p$ |
| {py:class}`~jmode.manifolds.grassmann.Grassmann` | An `(n, p)` frame representing its column space | $X^\mathsf{T} X=I_p$ |
| {py:class}`~jmode.manifolds.factor.Factor` | An `(n+1, p)` array stacking $X$ and $b^\mathsf{T}$ | $X^\mathsf{T} X=I_p$ |
| {py:class}`~jmode.manifolds.linkage.CircularLinkage` | A `(3, n)` array with one node per column | Each adjacent pair has its prescribed distance |
| {py:class}`~jmode.manifolds.linkage.TangentCircularLinkage` | A `(6, n)` array stacking positions and velocities | Positions satisfy the distance constraints and velocities are tangent |

## The manifold interface

The solver reads `shape` for the ambient state and `coshape` for constraint
residuals and multipliers. For a constraint $C(x)=0$, implement
`constraint(x)` and a normal correction `n_func(x, mu)` that is linear in the
multiplier. At feasible points the correction is a right inverse of the
linearized constraint, so $DC(x)N(x)\mu=\mu$ on the multiplier space.
For the frame manifolds, that space consists of symmetric matrices.

The default `aff_proj(x, v)` computes $v-N(x)DC(x)v$. Its transpose pulls
back ambient cotangents. The base class provides JAX defaults for several
derivatives and transpose products. A subclass can supply structured
implementations for its own constraint and projector. Implement
`approx_nearest` when callers need to turn an ambient array into a feasible
initial state.

```{eval-rst}
.. autoclass:: jmode.manifolds.global_manifold.GlobalManifold
   :members: constraint, d_constraint, d_constraint_adj, n_func, n_func_adj, d_n_func, x_n_func, aff_proj, aff_proj_T, d_aff_proj, x_aff_proj, approx_nearest, rand_ambient, rand_point, rand_vec
```

## Stiefel and Grassmann

Use `Stiefel((n, p), alpha)` for an ordered orthonormal frame and
`Grassmann((n, p))` for a subspace represented by an orthonormal frame.
On Grassmann, $X$ and $XQ$ represent the same subspace for any orthogonal
$Q\in\mathbb{R}^{p\times p}$. Its `hproj(X, V)` removes components inside
the span of $X$ and returns $V-X(X^\mathsf{T}V)$. Its
`tproj` and `aff_proj` enforce the tangent condition of the orthonormal
representative, which admits vertical directions of the form $X\Omega$
with skew-symmetric $\Omega$.

For both classes, choose $1\le p\le n$. The polar retraction
`approx_nearest(q)` requires a full-column-rank `q`. Use
`d_approx_nearest(q, dq)` to obtain the retracted point and its JVP.
`d_approx_nearest_T(q, pp)` pulls a cotangent back to `q`.

```python
from jmode.manifolds.grassmann import Grassmann
from jmode.utils.random import RandomKey

manifold = Grassmann((5, 2))
key = RandomKey(0)
frame = manifold.rand_point(key)
direction = manifold.hproj(frame, key.randn(frame.shape))
```

Here `frame.T @ frame` is the identity and `frame.T @ direction` is zero
up to floating-point error. For a Stiefel frame with a physical state column
attached, see {py:class}`~jmode.models.stiefel_lyapunov_ring_oscillator.StiefelWithState`.

```{eval-rst}
.. autoclass:: jmode.manifolds.stiefel.Stiefel
   :members: rand_point, constraint, approx_nearest, d_approx_nearest, d_approx_nearest_T
   :undoc-members:

.. autoclass:: jmode.manifolds.grassmann.Grassmann
   :members: tproj, hproj, hproj_T, aff_proj, vproj, rand_point, rand_hvec, rand_vvec, approx_nearest, d_approx_nearest, d_approx_nearest_T
   :undoc-members:
```

## Factor manifold

`Factor((n + 1, p), metric_pars)` stores the orthonormal loading frame $X$
in the first $n$ rows and the factor coordinates $b^\mathsf{T}$ in the last
row. The characteristic-space vector $Xb$ is invariant under rotating
both blocks on the right by the same orthogonal matrix. A retraction
orthonormalizes the loading frame and preserves the last row.

Pass three metric parameters `(alpha0, alpha1, alpha2)`, for example
`[1.0, 0.5, 1.0]` in Neural IPCA. `tproj` and `aff_proj` enforce the
frame tangent constraint. `hproj` also removes the motion from a shared
right rotation of the two blocks and uses the factor metric.
`hproj_T` is the corresponding ambient transpose operation.

```{eval-rst}
.. autoclass:: jmode.manifolds.factor.Factor
   :members: constraint, tproj, hproj, hproj_T, aff_proj, vproj, rand_point, rand_hvec, approx_nearest, d_approx_nearest, d_approx_nearest_T
   :undoc-members:
```

## Circular linkages

Construct either linkage class with a `base_point` of shape `(3, n)`
and a positive mass vector of shape `(n,)`. The base configuration
defines the reference squared edge lengths, including the edge from the
last node back to the first. Regular configurations have independent
edge constraints. The position projection uses the masses and a cyclic
tridiagonal constraint solve.

The tangent-bundle version adds velocity rows. If $x$ is the position
block and $v$ the velocity block, its two residual rows are $C(x)$ and
$DC(x)v$. `rand_point` on either class samples until the maximum absolute
constraint residual satisfies `tol`, or raises after `max_attempts`.
The [landing model](models.md#circular-linkage-landing) uses the tangent-bundle state.

```{eval-rst}
.. autoclass:: jmode.manifolds.linkage.CircularLinkage
   :members: constraint, d_constraint, aff_proj, aff_proj_T, approx_nearest, rand_point, rand_vec
   :undoc-members:

.. autoclass:: jmode.manifolds.linkage.TangentCircularLinkage
   :members: constraint, d_constraint, aff_proj, aff_proj_T, rand_point, rand_vec
   :undoc-members:
```
