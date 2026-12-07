import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from functools import partial


def rhs(z, d, a=1., b=1., omega=1.82, sigma=4.):
    m = len(d)
    y, u = z[:2]
    q, v = z[2:2+m], z[2+m:]

    r = q - jnp.roll(q, 1)
    g = r + r**3

    force = -d*v - b*(g - jnp.roll(g, -1))
    force = force.at[0].add(sigma*y)

    return jnp.concatenate((
        jnp.array([u, -a*(y*y-1)*u - omega**2*y]),
        v, force
    ))


def A_matrix(z, d, a=1., b=1., omega=1.82, sigma=4.):
    m = len(d)
    n = 2*m + 2
    y, u = z[:2]
    q = z[2:2+m]

    r = q - jnp.roll(q, 1)
    K = 1 + 3*r**2

    I = jnp.eye(m)
    D = I - jnp.roll(I, -1, axis=1)

    stiffness = -b * D.T @ (K[:, None] * D)

    A = jnp.zeros((n, n))
    A = A.at[0, 1].set(1.)
    A = A.at[1, 0].set(-omega**2 - 2*a*y*u)
    A = A.at[1, 1].set(-a*(y*y-1))

    A = A.at[2:2+m, 2+m:].set(I)
    A = A.at[2+m:, 2:2+m].set(stiffness)
    A = A.at[2+m:, 2+m:].set(-jnp.diag(d))
    A = A.at[2+m, 0].set(sigma)

    return A


def rk4_state(z, d, h, a, b, omega, sigma):
    F = lambda z: rhs(z, d, a, b, omega, sigma)

    k1 = F(z)
    k2 = F(z + h*k1/2)
    k3 = F(z + h*k2/2)
    k4 = F(z + h*k3)

    return z + h*(k1 + 2*k2 + 2*k3 + k4)/6


def rk4_tangent(z, Q, d, h, a, b, omega, sigma):
    def F(z, Q):
        return (rhs(z, d, a, b, omega, sigma),
                A_matrix(z, d, a, b, omega, sigma) @ Q)

    k1, l1 = F(z, Q)
    k2, l2 = F(z+h*k1/2, Q+h*l1/2)
    k3, l3 = F(z+h*k2/2, Q+h*l2/2)
    k4, l4 = F(z+h*k3, Q+h*l3)

    z = z + h*(k1 + 2*k2 + 2*k3 + k4)/6
    Q = Q + h*(l1 + 2*l2 + 2*l3 + l4)/6
    return z, Q


@partial(jax.jit, static_argnames=(
    "n_burn", "n_blocks", "steps_per_qr", "p"
))
def lyapunov_qr(
    d, z0, h,
    n_burn=2000,
    n_blocks=2000,
    steps_per_qr=10,
    p=4,
    a=1., b=1., omega=1.82, sigma=4.
):
    """
    Leading p Lyapunov exponent estimates via periodic QR.

    Burn-in time = n_burn * h
    Measurement time = n_blocks * steps_per_qr * h
    """

    # 1. Burn-in: integrate nonlinear trajectory
    def burn(z, _):
        z = rk4_state(z, d, h, a, b, omega, sigma)
        return z, None

    z, _ = jax.lax.scan(burn, z0, None, length=n_burn)

    # 2. Initial random orthonormal frame
    key = jax.random.PRNGKey(0)
    Q, _ = jnp.linalg.qr(
        jax.random.normal(key, (len(z0), p), dtype=z0.dtype)
    )

    # 3. Periodic QR
    def block(carry, _):
        z, Q, logs = carry

        def inner(_, zq):
            zi, Qi = zq
            return rk4_tangent(
                zi, Qi, d, h, a, b, omega, sigma
            )

        z, Qtrial = jax.lax.fori_loop(
            0, steps_per_qr, inner, (z, Q)
        )

        Q, R = jnp.linalg.qr(Qtrial)
        logs = logs + jnp.log(jnp.abs(jnp.diag(R)))

        return (z, Q, logs), None

    initial = (z, Q, jnp.zeros(p))

    (_, _, logs), _ = jax.lax.scan(
        block, initial, None, length=n_blocks
    )

    T = n_blocks * steps_per_qr * h
    return logs / T
