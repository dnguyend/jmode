import jax.numpy as jnp
from jax import jit

from .stiefel_lyapunov_exponent import StiefelLEODEBase
from ..manifolds.stiefel import Stiefel


class StiefelLyapunovRingOscillatorODE(StiefelLEODEBase):
    """Ring oscillator Jacobian at ``self.z`` with damping ``alp``.

    Call ``initialize_z`` before tracing the operator.
    """

    def __init__(self, man, ambient_integrator_class, static_pars, *,
                 initial_frame=None, frame_seed: int = 0):
        super().__init__(man, ambient_integrator_class, static_pars,
                         initial_frame=initial_frame, frame_seed=frame_seed)
        self.a, self.b, self.omega, self.sigma = static_pars[:4]
        self.m = static_pars[4]

    def initialize_z(self, z=None):
        """Set and return the fixed reference state in ``(y, u, q, v)`` order."""
        shape = (2 * self.m + 2,)
        if z is None:
            z = jnp.zeros(shape).at[0].set(1.0)
        else:
            z = jnp.asarray(z)
            if z.shape != shape:
                raise ValueError(f"Expected reference state with shape {shape}, got {z.shape}")
            z = z.astype(jnp.result_type(z, 1.0))
        self.z = z
        return z

    @jit(static_argnums=(0,))
    def _A_matrix(self, t, x, alp):
        a, b, omega, sigma = self.a, self.b, self.omega, self.sigma

        d = alp
        z = self.z
        m = d.shape[0]
        n = 2*m + 2

        y, u = z[:2]
        q = z[2:2+m]

        r = q - jnp.roll(q, 1)
        K = 1.0 + 3.0*r**2

        E = jnp.eye(m, dtype=z.dtype)
        Dmat = E - jnp.roll(E, -1, axis=1)

        stiffness = -b * (Dmat.T @ (K[:, None] * Dmat))

        A = jnp.zeros((n, n), dtype=z.dtype)
        A = A.at[0, 1].set(1.0)
        A = A.at[1, 0].set(-omega**2 - 2*a*y*u)
        A = A.at[1, 1].set(-a*(y*y - 1))

        A = A.at[2:2+m, 2+m:].set(E)
        A = A.at[2+m:, 2:2+m].set(stiffness)
        A = A.at[2+m:, 2+m:].set(-jnp.diag(d))
        A = A.at[2+m, 0].set(sigma)

        return A

    @jit(static_argnums=(0,))
    def Ax(self, t, x, alp):
        """Apply the Jacobian using nearest-neighbor differences on the ring."""
        return self._ax_at_state(self.z, x, alp)

    def _ax_at_state(self, z, x, alp):
        m = alp.shape[0]
        y, u = z[:2]
        q = z[2:2 + m]

        coordinate_axis = -2 if x.ndim > 1 else 0
        directions = jnp.moveaxis(x, coordinate_axis, 0)
        dy, du = directions[:2]
        dq = directions[2:2 + m]
        dv = directions[2 + m:]
        coefficient_shape = (m,) + (1,) * (directions.ndim - 1)

        bond_stiffness = 1.0 + 3.0 * (q - jnp.roll(q, 1)) ** 2
        bond_displacement = dq - jnp.roll(dq, 1, axis=0)
        bond_force = bond_stiffness.reshape(coefficient_shape) * bond_displacement
        ring_acc = -self.b * (bond_force - jnp.roll(bond_force, -1, axis=0))
        ring_acc = ring_acc - alp.reshape(coefficient_shape) * dv
        ring_acc = ring_acc.at[0].add(self.sigma * dy)

        driver_acc = (-self.omega**2 - 2 * self.a * y * u) * dy - self.a * (y**2 - 1) * du
        result = jnp.concatenate((jnp.stack((du, driver_acc)), dv, ring_acc))
        return jnp.moveaxis(result, 0, coordinate_axis)


class StiefelWithState(Stiefel):
    """A Stiefel frame with one unconstrained state column prepended."""

    def __init__(self, frame_shape, alpha):
        super().__init__(frame_shape, alpha)
        n, p = self.shape
        self.shape = (n, p + 1)
        self.dim += n

    def constraint(self, x):
        return super().constraint(x[:, 1:])

    def n_func(self, x, mu):
        return jnp.concatenate((jnp.zeros_like(x[:, :1]), super().n_func(x[:, 1:], mu)), axis=1)

    def approx_nearest(self, x):
        return jnp.concatenate((x[:, :1], super().approx_nearest(x[:, 1:])), axis=1)


class StiefelLyapunovEvolvingRingOscillatorODE(StiefelLyapunovRingOscillatorODE):
    """Evolve the oscillator and its orthonormal frame with parameters ``(d, x0)``.

    The first column of ``x0`` is the oscillator state and the remaining
    columns form an initially orthonormal frame. Use ``StiefelWithState``.
    """

    def x_0(self, alp):
        """Return the supplied combined initial state from ``(d, x0)``."""
        return alp[1]

    def rhs(self, z, d):
        """Evaluate the physical oscillator dynamics with damping vector ``d``."""
        m = d.shape[0]
        y, u = z[:2]
        q, v = z[2:2 + m], z[2 + m:]
        r = q - jnp.roll(q, 1)
        force = r + r**3
        acceleration = -d * v - self.b * (force - jnp.roll(force, -1))
        acceleration = acceleration.at[0].add(self.sigma * y)
        driver = jnp.stack((u, -self.a * (y**2 - 1) * u - self.omega**2 * y))
        return jnp.concatenate((driver, v, acceleration))

    @jit(static_argnums=(0,))
    def Ax(self, t, x, alp):
        """Apply the current oscillator Jacobian to the frame columns in ``x``."""
        return self._ax_at_state(x[:, 0], x[:, 1:], alp[0])

    @jit(static_argnums=(0,))
    def vector_field(self, t, x, alp):
        """Evolve the oscillator state and its orthonormal frame together."""
        frame = x[:, 1:]
        ax = self.Ax(t, x, alp)
        projected = frame.T @ ax
        frame_dot = ax - frame @ projected + frame @ self.loskew(projected)
        return jnp.concatenate((self.rhs(x[:, 0], alp[0])[:, None], frame_dot), axis=1)

    @jit(static_argnums=(0,))
    def bfun(self, t, x, alp):
        """Return the upper triangular correction for the current frame."""
        projected = x[:, 1:].T @ self.Ax(t, x, alp)
        return projected - self.loskew(projected)
