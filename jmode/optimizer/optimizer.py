"""
Riemannian Trust Region (RTR) Optimizer in JAX
================================================
Implements the Riemannian Trust Region algorithm (Absil, Baker & Gallivan 2007)
for optimization on Riemannian manifolds.

Supported manifolds:
  - Stiefel manifold  St(n, p) : orthonormal frames  (n x p, p <= n)
  - Sphere            S^{n-1}  : unit vectors         (n,)
  - SPD manifold      Sym+(n)  : symmetric pos-def    (n x n)

Usage
-----
    from riemannian_trust_region import rtr, stiefel, sphere

    # Minimise the Rayleigh quotient on the Stiefel manifold
    A = jnp.array(...)                      # (n x n) symmetric matrix
    cost  = lambda X: jnp.trace(X.T @ A @ X)
    grad  = jax.grad(cost)

    X0 = stiefel.rand_point(key, n=6, p=3)
    X_opt, info = rtr(cost, grad, X0, manifold=stiefel, max_iter=200)
"""

from __future__ import annotations
from typing import NamedTuple, Callable, Any
import jax
import jax.numpy as jnp
import jax.random as jr
from functools import partial

# ──────────────────────────────────────────────────────────────────────────────
# Type aliases
# ──────────────────────────────────────────────────────────────────────────────
Array = jax.Array
Manifold = Any   # duck-typed protocol below


# ──────────────────────────────────────────────────────────────────────────────
# RTR state / info
# ──────────────────────────────────────────────────────────────────────────────
class RTRState(NamedTuple):
    point:    Array        # current iterate on the manifold
    cost:     Array        # f(point)
    grad_norm: Array       # ||riemannian gradient||
    delta:    Array        # current trust-region radius
    iter:     int          # iteration counter
    n_reject: int          # cumulative rejected steps


class RTRResult(NamedTuple):
    point:    Array
    cost:     Array
    grad_norm: Array
    n_iter:   int
    n_reject: int
    converged: bool

    
class OptState(NamedTuple):
    x: jax.Array          # current point on the manifold
    step: int             # iteration counter
    grad_norm: float      # Riemannian gradient norm (for convergence)
     

# ──────────────────────────────────────────────────────────────────────────────
# Truncated CG (tCG) for the trust-region sub-problem
# ──────────────────────────────────────────────────────────────────────────────
def _tCG(
    hess_vec: Callable[[Array], Array],  # tangent -> tangent  (Hessian action)
    rgrad:    Array,                      # Riemannian gradient (tangent vector)
    inner:    Callable[[Array, Array], Array],
    delta:    float,
    kmax:     int = 50,
    tol:      float = 1e-10,
) -> Array:
    """
    Steihaug–Toint truncated CG on the tangent space.

    Minimises the quadratic model
        m(η) = <rgrad, η> + ½ <η, Hess[η]>
    subject to ||η|| ≤ delta  (trust-region constraint).

    Returns the step η* (tangent vector at the current point).
    """
    theta = 0.5    # forcing term exponent  (0 < theta ≤ 1)

    eta  = jnp.zeros_like(rgrad)   # iterate (tangent vector)
    r    = rgrad                   # residual  r = rgrad + Hess eta  (initially rgrad)
    p    = -r                      # search direction

    r_inner = inner(r, r)
    stop_tol = jnp.minimum(tol, r_inner ** theta)

    def body(carry):
        eta, r, p, r_inner, _step = carry

        Hp      = hess_vec(p)
        pHp     = inner(p, Hp)
        alpha   = r_inner / (pHp + 1e-30)

        eta_new = eta + alpha * p

        # Check trust-region boundary
        eta_new_norm2 = inner(eta_new, eta_new)
        # If we exit the TR, compute boundary step
        eta_norm2 = inner(eta, eta)
        ep        = inner(eta, p)
        pp        = inner(p, p)
        # Solve  ||eta + tau*p||² = delta²   for tau > 0
        discriminant = jnp.maximum(ep**2 - pp*(eta_norm2 - delta**2), 0.0)
        tau      = (-ep + jnp.sqrt(discriminant)) / (pp + 1e-30)
        eta_bnd  = eta + tau * p

        # Use boundary step if we exit the TR or if pHp <= 0
        use_bnd  = (pHp <= 0) | (eta_new_norm2 >= delta**2)
        eta_out  = jnp.where(use_bnd, eta_bnd, eta_new)

        r_new     = r + alpha * Hp
        r_inner_new = inner(r_new, r_new)
        beta      = r_inner_new / (r_inner + 1e-30)
        p_new     = -r_new + beta * p

        return eta_out, r_new, p_new, r_inner_new, use_bnd

    def cond(carry):
        eta, r, p, r_inner, use_bnd = carry
        return (~use_bnd) & (r_inner > stop_tol)

    eta, *_ = jax.lax.while_loop(
        cond, body,
        (eta, r, p, r_inner, jnp.array(False))
    )
    return eta


# ──────────────────────────────────────────────────────────────────────────────
# Manifold definitions
# ──────────────────────────────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────────────────────────────
# Core RTR algorithm
# ──────────────────────────────────────────────────────────────────────────────

def rtr(
    cost:     Callable[[Array], Array],
    egrad_fn: Callable[[Array], Array],
    x0:       Array,
    manifold: Any,
    *,
    ehess_fn:    Callable[[Array, Array], Array] | None = None,
    max_iter:    int   = 500,
    tol:         float = 1e-6,
    delta0:      float = 1.0,
    delta_max:   float = 8.0,
    delta_min:   float = 1e-10,
    rho_prime:   float = 0.1,   # acceptance threshold
    rho_good:    float = 0.9,   # radius expansion threshold
    rho_bad:     float = 0.25,  # radius shrinkage threshold
    kmax_inner:  int   = 50,
    verbosity:   int   = 1,
) -> tuple[Array, RTRResult]:
    """
    Riemannian Trust Region optimiser.

    Parameters
    ----------
    cost      : scalar-valued function on the manifold
    egrad_fn  : Euclidean (ambient) gradient of cost
    x0        : initial point on the manifold
    manifold  : manifold object (stiefel / sphere / spd or custom)
    ehess_fn  : Euclidean Hessian-vector product  (X, eta) -> array
                If None, computed by forward-over-reverse AD.
    max_iter  : maximum number of outer iterations
    tol       : convergence tolerance on ||rgrad||
    delta0    : initial trust-region radius
    delta_max : maximum trust-region radius
    rho_prime : minimum acceptance ratio
    rho_good  : ratio above which radius is expanded
    rho_bad   : ratio below which radius is shrunk
    kmax_inner: max tCG inner iterations
    verbosity : 0 = silent, 1 = final, 2 = per-iteration

    Returns
    -------
    x_opt  : optimised point on the manifold
    result : RTRResult named-tuple with convergence info
    """

    # Build Euclidean Hessian-vector product via AD if not provided
    if ehess_fn is None:
        def ehess_fn(x: Array, v: Array) -> Array:
            # Forward-over-reverse  (efficient for moderate sizes)
            g = lambda y: egrad_fn(y)
            _, hvp = jax.jvp(g, (x,), (v,))
            return hvp

    x     = x0
    delta = jnp.array(delta0)
    n_reject = 0

    if verbosity >= 1:
        header = f"{'iter':>6}  {'cost':>14}  {'||rgrad||':>12}  {'delta':>10}  {'rho':>8}"
        print(header)
        print("-" * len(header))

    for k in range(max_iter):
        f_x    = cost(x)
        eg     = egrad_fn(x)
        rgrad  = manifold.proj_inv_g(x, eg)
        gnorm  = jnp.sqrt(manifold.inner(x, rgrad, rgrad))

        if gnorm < tol:
            if verbosity >= 1:
                print(f"\nConverged at iteration {k}:  ||rgrad|| = {gnorm:.3e}")
            return x, RTRResult(x, f_x, gnorm, k, n_reject, True)

        # ── Hessian-vector product in tangent space ──────────────────────────
        def hess_vec(eta: Array) -> Array:
            return manifold.hess_vec(egrad_fn, ehess_fn, x, rgrad, eta)

        # ── Solve trust-region sub-problem via tCG ───────────────────────────
        eta = _tCG(
            hess_vec,
            rgrad,
            lambda u, v: manifold.inner(x, u, v),
            delta=float(delta),
            kmax=kmax_inner,
        )

        # ── Compute actual vs predicted reduction ────────────────────────────
        x_new  = manifold.retract(x, eta)
        f_new  = cost(x_new)

        m_eta  = (manifold.inner(x, rgrad, eta)
                  + 0.5 * manifold.inner(x, hess_vec(eta), eta))
        rho    = (f_x - f_new) / (-m_eta + 1e-30)   # actual / predicted

        if verbosity >= 2:
            print(f"{k:>6d}  {float(f_x):>14.6f}  {float(gnorm):>12.3e}"
                  f"  {float(delta):>10.3e}  {float(rho):>8.4f}")

        # ── Update radius ─────────────────────────────────────────────────────
        if rho < rho_bad:
            delta = jnp.maximum(delta * 0.25, delta_min)
        elif rho > rho_good and jnp.abs(manifold.inner(x, eta, eta) - delta**2) < 1e-8 * delta**2:
            delta = jnp.minimum(2.0 * delta, delta_max)

        # ── Accept or reject step ─────────────────────────────────────────────
        if rho >= rho_prime:
            x = x_new
        else:
            n_reject += 1

    f_final = cost(x)
    eg      = egrad_fn(x)
    rgrad   = manifold.proj_inv_g(x, eg)
    gnorm   = jnp.sqrt(manifold.inner(x, rgrad, rgrad))

    if verbosity >= 1:
        print(f"\nReached max_iter={max_iter}.  ||rgrad|| = {gnorm:.3e}")

    return x, RTRResult(x, f_final, gnorm, max_iter, n_reject, gnorm < tol)

def riemannian_steepest_descent(
    f: Callable[[jax.Array], float],
    grad_f,
    x0: jax.Array,
    man: Any,
    lr: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-6,
    verbose: bool = False,
) -> OptState:

    # grad_f = jax.grad(f)
 
    # JIT-compile the inner step
    @jax.jit
    def step_fn(x: jax.Array):
        euc_grad = grad_f(x)                      # Euclidean gradient
        riem_grad = man.proj_inv_g(x, euc_grad)           # Riemannian gradient
        x_new = man.retract(x, -lr * riem_grad)        # retraction step
        grad_norm = jnp.linalg.norm(riem_grad)
        return x_new, grad_norm
 
    x = x0
    grad_norm = jnp.inf
 
    for i in range(max_iter):
        x, grad_norm = step_fn(x)
 
        if verbose and i % 100 == 0:
            print(f"  iter {i:5d} | f = {float(f(x)):.6f} | ||grad_R|| = {float(grad_norm):.2e}")
 
        if float(grad_norm) < tol:
            if verbose:
                print(f"  Converged at iter {i} (||grad_R|| = {float(grad_norm):.2e})")
            break
 
    return OptState(x=x, step=i + 1, grad_norm=float(grad_norm))
