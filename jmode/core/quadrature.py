"""Node weights for path integrals on uniform time grids."""

import jax
import jax.numpy as jnp
from functools import partial

#: Canonical method names accepted by :func:`integration_weights`.
INTEGRATION_WEIGHT_METHODS = (
    "right",
    "trapezoid",
    "simpson",
    "simpson38",
    "newtoncotes",
)


@partial(jax.jit, static_argnames=("N", "method"))
def integration_weights(
        N: int, t0: float | jax.Array, tf: float | jax.Array, method: str = "trapezoid",
) -> jax.Array:
    """Return ``N+1`` quadrature weights on a uniform grid from ``t0`` to ``tf``.

    ``N`` counts intervals and must be positive. Multiply each sampled
    integrand value by its node's weight and sum over nodes. Names are
    case-insensitive with hyphens and underscores ignored.

    ``right`` (``riemann``) uses right endpoints, and ``trapezoid`` (``trap``)
    averages endpoints. ``simpson`` (``simpson13``) uses Simpson's 1/3 rule
    and a final 3/8 panel when ``N`` is odd. ``simpson38`` (``38``) uses
    Simpson's 3/8 rule with 1/3 panels to cover remaining intervals. Both
    Simpson options require at least two intervals. ``newtoncotes`` (``nc6``)
    uses six-interval closed Newton–Cotes panels with end corrections and
    requires at least six intervals.
    """
    h = (tf - t0) / N
    c = jnp.zeros(N + 1)
    method = method.lower().replace("-", "").replace("_", "")

    if method in ("right", "riemann"):
        c = c.at[1:].set(1.0)

    elif method in ("trapezoid", "trap"):
        c = jnp.ones(N + 1)
        c = c.at[0].set(0.5)
        c = c.at[-1].set(0.5)

    elif method in ("simpson", "simpson13"):
        if N < 2:
            raise ValueError("Simpson requires N >= 2")

        end = N if N % 2 == 0 else N - 3
        idx = 2 * jnp.arange(end // 2)
        c = c.at[idx[:, None] + jnp.arange(3)].add(
            jnp.array([1., 4., 1.]) / 3
        )

        if N % 2:
            c = c.at[N-3:N+1].add(
                3 * jnp.array([1., 3., 3., 1.]) / 8
            )

    elif method in ("simpson38", "38"):
        if N < 2:
            raise ValueError("Simpson 3/8 requires N >= 2")

        q, r = divmod(N, 3)
        if r == 1:
            q -= 1

        idx = 3 * jnp.arange(q)
        c = c.at[idx[:, None] + jnp.arange(4)].add(
            3 * jnp.array([1., 3., 3., 1.]) / 8
        )

        if r == 1:
            c = c.at[N-4:N-1].add(jnp.array([1., 4., 1.]) / 3)
            c = c.at[N-2:N+1].add(jnp.array([1., 4., 1.]) / 3)
        elif r == 2:
            c = c.at[N-2:N+1].add(jnp.array([1., 4., 1.]) / 3)

    elif method in ("newtoncotes", "nc6"):
        if N < 6:
            raise ValueError("nc6 requires N >= 6")

        q, r = divmod(N, 6)
        w = jnp.array([41., 216., 27., 272., 27., 216., 41.]) / 140

        idx = 6 * jnp.arange(q)
        c = c.at[idx[:, None] + jnp.arange(7)].add(w)

        # Exact degree-6 interpolation weights for remaining intervals
        if r:
            corrections = {
                1: ([-863, 6312, -20211, 37504, -46461, 65112, 19087], 60480),
                2: ([-37, 264, -807, 1328, 33, 5640, 1139], 3780),
                3: ([-29, 216, -729, 2176, 1161, 3240, 685], 2240),
                4: ([-8, 48, 174, 1504, 384, 1392, 286], 945),
                5: ([-275, 5640, 11625, 16000, 6375, 17400, 3715], 12096),
            }
            numerator, denominator = corrections[r]
            c = c.at[-7:].add(jnp.array(numerator) / denominator)

    else:
        raise ValueError(f"Unknown method: {method}")

    return h * c
