"""Sphere with variable metric
We propose a simple metric which is position dependent
but Levi-Civita connection and projection are easy to compute
"""
from typing import Type, Callable, Any
from jax import jit, jvp, vjp, lax, Array

import jax.numpy as jnp
from ..manifolds.global_manifold import GlobalManifold


type Numeric = float | Array


def checkpoint_grid(n_steps, r):
    """Return increasing checkpoint indices, including 0 and N.

    Example: checkpoint_grid(30, 2) -> [0, 6, 13, 19, 24, 28, 30].
    30 is the terminal endpoint, also stored transiently in the forward pass.
    """
    n_steps, r = int(n_steps), int(r)
    if n_steps < 0 or r < 1:
        raise ValueError("Need n_steps >= 0 and r >= 1")
    if n_steps == 0:
        return [0]

    # Work backwards from the last checkpoint, n-r.
    if n_steps <= r:
        return [0, n_steps]
    c = n_steps - r
    points = [n_steps, c]
    j = 2
    while c > 0:
        c = max(0, c - (r + j))
        points.append(c)
        j += 1
    return points[::-1]


class ParametrizedODE():
    """Parametrized SDE on a manifold.
    man must be of type global_manifold
    """
    def __init__(self, man: GlobalManifold,
                 ambient_integrator_class: Type,
                 static_pars: list) -> None:
        self.man = man
        self.ambient_integrator = ambient_integrator_class(self)
        self.static_pars = static_pars
        self.F_ymu_tol = 1e-8

    def name(self) -> str:
        """ name of the manifold.
        """
        raise NotImplementedError

    def x_0(self, alph: Array) -> Array:
        """ initial point
        """
        raise NotImplementedError

    def vector_field(self, t: Numeric, x: Array, alp: Array) -> Array:
        raise NotImplementedError

    @jit(static_argnums=(0,))
    def da_x_0(self, alp: Array, dalp: Array) -> tuple[Array, Array]:
        return jvp(self.x_0, (alp,), (dalp,))

    @jit(static_argnums=(0,))
    def da_x_0_T(self, alp: Array, b: Array) -> Array:
        # return grad(lambda alp: jnp.sum(self.x_0(alp)*b))(alp)
        return vjp(self.x_0, alp)[1](b)[0]

    @jit(static_argnums=(0,))
    def dxa_vector_field(self, t: Numeric, x: Array, alp: Array,
                         dx: Array, dalp: Array) -> tuple[Array, Array, Array]:
        return *jvp(lambda x: self.vector_field(t, x, alp), (x,), (dx,)), \
            jvp(lambda alp: self.vector_field(t, x, alp), (alp,), (dalp,))[1]

    @jit(static_argnums=(0,))
    def da_vector_field_adj(self, t: Numeric, x: Array,
                            alp: Array, pp: Array) -> Array:
        # return grad(lambda alp: self.man.inner_ambient(
        #    self.vector_field(t, x, alp), a))(alp)
        return vjp(lambda alp: self.vector_field(t, x, alp), alp)[1](pp)[0]

    @jit(static_argnums=(0,))
    def partial_x_vector_field_adj(
            self, t: Numeric, x: Array, alp: Array, pp: Array) -> Array:
        """
        """
        # return grad(lambda x: self.man.inner_ambient(
        #    self.vector_field(t, x, alp), pp))(x)
        return vjp(lambda x: self.vector_field(t, x, alp), x)[1](pp)[0]

    def initialize_mu(self) -> Array:
        return self.man.zeros_coshape()

    @jit(static_argnums=(0,))
    def forward_step(self, t0: Numeric, t1: Numeric, y0: Array,
                     y: Array, mu: Array, alp: Array, n_iters: int) -> tuple[Array, Array]:
        man = self.man
        abi = self.ambient_integrator

        def body_fn(_: Any, carry: tuple[Array, Array]) -> tuple[Array, Array]:
            y, mu = carry
            diff = y - man.n_func(y, mu) - y0 - (t1-t0) * abi.K(t0, t1-t0, y0, y, alp)
            diff1 = man.constraint(y)
            dmu = man.d_constraint(y, diff) - diff1
            dy = -diff + man.n_func(y, dmu)
            return y + dy, mu + dmu

        y, mu = lax.fori_loop(0, n_iters, body_fn, (y, mu))
        return y, mu

    @jit(static_argnums=(0,))
    def backward_step(
            self, t1: Numeric, t0: Numeric, y0: Array, y: Array,
            mu: Array, alp: Array, n_iters: int) -> tuple[Array, Array]:
        man = self.man
        abi = self.ambient_integrator

        def body_fn(_: Any, carry: tuple[Array, Array]) -> tuple[Array, Array]:
            y0, mu = carry
            diff = y0 + (t1-t0) * abi.K(t0, t1-t0, y0, y, alp) \
                - y + man.n_func(y, mu)
            diff1 = man.constraint(y0)
            dmu = -man.d_constraint(y0, diff) + diff1
            dy0 = -diff - man.n_func(y0, dmu)
            return y0 + dy0, mu + dmu

        y0, mu = lax.fori_loop(0, n_iters, body_fn, (y0, mu))
        return y0, mu

    @jit(static_argnames=("self"))
    def bad_forward_segment(self, y0, mu0, alp, ts, a, b, save_keys, n_inner):
        # keys contains unique, increasing, 1-based step numbers.
        # Requires at least one key.
        n_keys = save_keys.shape[0]
        saved = (jnp.zeros((n_keys,) + (y0.shape)),
                 jnp.zeros((n_keys,) + (mu0.shape)))

        def body(i, carry):
            y0, mu0, saved, next_key = carry
            y, mu = self.forward_step(
                ts[i-1], ts[i], y0, y0[...], mu0[...], alp, n_inner)

            position = jnp.minimum(next_key, save_keys.shape[0] - 1)
            keep = (next_key < save_keys.shape[0]) & (i + 1 == save_keys[position])

            saved = lax.cond(
                keep,
                lambda buf: (buf[0].at[position].set((y)),
                             buf[1].at[position].set((mu))),
                lambda buf: buf,
                saved,
            )
            return y, mu, saved, next_key + keep.astype(jnp.int32)

        _, _, saved, _ = lax.fori_loop(
            a, b, body, (y0, mu0, saved, jnp.int32(0))
        )
        return saved

    @jit(static_argnames=("self", "n_inner", "initially_saved"))
    def forward_segment(
            self, ts, y0, y, mu, alp, n_inner, initially_saved=()):
        n_steps = len(ts) - 1

        # Always save the initial and final states
        indices = sorted((set(initially_saved) | {n_steps}) - {0})

        saved = {0: (y0, mu)}

        def body(i, state):
            y0, y, mu = state

            y, mu = self.forward_step(
                ts[i], ts[i+1], y0, y, mu, alp, n_inner
            )

            return y[...], y, mu

        state = (y0, y, mu)
        start = 0

        for end in indices:
            state = lax.fori_loop(start, end, body, state)
            saved[end] = (state[1], state[2])
            start = end

        return saved
    
    def adjoint_gradient(self, alp: Array,
                         fg_path_pay_off: Callable[[Numeric, Array, Array],
                                                   tuple[Numeric, Array, Array]] | None,
                         fg_final_pay_off: Callable[[Numeric, Array, Array],
                                                    tuple[Numeric, Array, Array]],
                         ts: Array, n_inner: int) -> \
            tuple[Array, Array, Numeric, Numeric, Numeric, Array,
                  Array, Array, Array, Array]:
        abi = self.ambient_integrator
        man = self.man
        y0 = self.x_0(alp)
        y = y0[...]
        mu = self.initialize_mu()

        r = 1
        n_steps = ts.shape[0]-1
        cpts = checkpoint_grid(n_steps, 1)
        initially_saved = tuple(sorted(
            (set(cpts) | set(range(max(0, n_steps - r), n_steps))) &
            set(range(1, n_steps+1))))
        saved = self.forward_segment(
            ts, y0, y, mu, alp, n_inner, initially_saved)
        """
        saved = {0: (y0, mu)}
        for i in range(1, n_steps+1):
            y, mu = self.forward_step(ts[i-1], ts[i], y0, y, mu, alp, n_inner)
            if i in initially_saved:
                saved[i] = (y, mu)
            y0 = y[...]
        """

        y_final = saved[n_steps][0]
        f_final, egf_x, egf_alp0 = fg_final_pay_off(ts[-1], y_final, alp)
        a_i = egf_x
        # y_final = y[...]
        path_sum: Numeric = jnp.array(0.)
        g_path_sum_a = jnp.zeros_like(alp)
        g_phi_a = jnp.zeros_like(alp)

        # + [(n_steps, n_steps+1)]
        intervals = list(zip(cpts[:-1], cpts[1:]))
        for block_number, (a, b) in reversed(list(enumerate(intervals))):
            for j in range(a+1, b):
                if j not in saved:
                    saved[j] = self.forward_step(
                        ts[j-1], ts[j], saved[j-1][0], saved[j-1][0][...], saved[j-1][1], alp, n_inner)
            """
            if a+1 < b:
                savej = self.forward_segment(
                    ts[a:b], saved[a][0], saved[a][0][...],
                    saved[a][1][...], alp, n_inner, tuple(range(1, b-a)))
                # saved.update(savej)
                saved.update({a + j: state for j, state in savej.items()})
            """
            
            for j in range(b-1, a-1, -1):
                yj, muj = saved[j]
                yj1, muj1 = saved[j+1]
                
                if fg_path_pay_off:
                    f_path, eg_path_x, eg_path_a = fg_path_pay_off(ts[j+1], yj1, alp)
                    hj = ts[j+1] - ts[j]
                    g_path_sum_a += eg_path_a*hj
                    path_sum += f_path*hj

                    # g_path_sum_x += eg_path_x*h
                    # a_i = a_i+ eg_path_x*h
                    a_hat = self.solve_F_ymu_adj(
                        ts[j+1], hj, yj, yj1, muj1, alp,
                        a_i + eg_path_x*hj, jnp.zeros_like(muj), n_inner)[0]
                    a_i = man.aff_proj_T(
                        yj, a_hat
                        + hj*abi.Kx0_adj(ts[j], hj, yj, yj1, alp, a_hat))
                    g_phi_a += hj*abi.Kalp_adj(ts[j], hj, yj, yj1, alp, a_hat)
                else:
                    hj = ts[j+1] - ts[j]
                    a_hat = self.solve_F_ymu_adj(
                        ts[j+1], hj, yj, yj1, muj1, alp,
                        a_i, jnp.zeros_like(muj), n_inner)[0]
                    a_i = man.aff_proj_T(
                        yj,
                        a_hat
                        + hj*abi.Kx0_adj(ts[j], hj, yj, yj1, alp, a_hat))
                    g_phi_a += hj*abi.Kalp_adj(ts[j], hj, yj, yj1, alp, a_hat)

            # mu = mu0.copy()
        egf_alp_tot = egf_alp0 + g_path_sum_a + g_phi_a + self.da_x_0_T(alp, a_i)
        return y, y_final, f_final, path_sum, f_final+path_sum, egf_alp0, \
            g_path_sum_a, g_phi_a, self.da_x_0_T(alp, a_i), egf_alp_tot

    @jit(static_argnums=(0, 2, 3))
    def integrate_(self, alp: Array,
                   fg_path_pay_off: Callable[[Numeric, Array, Array],
                                            tuple[Numeric, Array, Array]] | None,
                   fg_final_pay_off: Callable[[Numeric, Array, Array],
                                             tuple[Numeric, Array, Array]],
                   ts: Array, n_inner: int) ->\
            tuple[Array, Numeric, Numeric, Numeric]:
        
        y0 = self.x_0(alp)
        y = y0[...]
        mu = self.initialize_mu()

        ti = ts[0]
        path_sum: Numeric = 0.

        for ti1 in ts[1:]:
            y, mu = self.forward_step(ti, ti1, y0, y, mu, alp, n_inner)
            if fg_path_pay_off is not None:
                f_path, _, _ = fg_path_pay_off(ti1, y, alp)
                path_sum += f_path*(ti1-ti)

            y0 = y[...]
            ti = ti1

        f_final, _, _ = fg_final_pay_off(ts[-1], y, alp)
        return y, f_final, path_sum, f_final+path_sum

    @jit(static_argnums=(0, 2, 3, 5))
    def integrate(self, alp, fg_path_pay_off, fg_final_pay_off, ts, n_inner):
        y = self.x_0(alp)
        mu = self.initialize_mu()
        path_sum = jnp.zeros((), dtype=jnp.result_type(y, ts))

        def step(carry, times):
            y, mu, path_sum = carry
            ti, ti1 = times

            y, mu = self.forward_step(
                ti, ti1, y, y, mu, alp, n_inner
            )

            if fg_path_pay_off is not None:
                f_path, _, _ = fg_path_pay_off(ti1, y, alp)
                path_sum = path_sum + f_path * (ti1 - ti)

            return (y, mu, path_sum), None

        (y, mu, path_sum), _ = lax.scan(
            step,
            (y, mu, path_sum),
            (ts[:-1], ts[1:]),
        )

        f_final, _, _ = fg_final_pay_off(ts[-1], y, alp)
        return y, f_final, path_sum, f_final + path_sum

    @jit(static_argnums=(0,))
    def solve_kpp_inv_F_ymu_adj(
            self, t, h, y0, y, mu, alp, ry, rmu, n_inner):
        mnf = self.man
        abi = self.ambient_integrator

        def cond_fn(carry):
            _, _, i, difference = carry
            return (i < n_inner) & (difference >= self.F_ymu_tol)

        def body_fn(carry):
            ay, amu, i, _ = carry
            amu = rmu

            ay_CpTNTamu = ay - mnf.d_constraint_adj(
                y, amu + mnf.n_func_adj(y, ay)
            )

            new_ay = (
                ry
                + mnf.x_n_func(y, ay_CpTNTamu, mu)
                + h * abi.Kx1_adj(t, h, y0, y, alp, ay_CpTNTamu)
            )

            difference = jnp.linalg.norm(new_ay - ay)
            return new_ay, amu, i + 1, difference

        initial = (
            ry, rmu, jnp.int32(0),
            jnp.asarray(jnp.inf, dtype=ry.real.dtype),
        )
        ay, amu, _, _ = lax.while_loop(cond_fn, body_fn, initial)

        return ay, amu

    @jit(static_argnums=(0,))
    def old_solve_kpp_inv_F_ymu_adj(
            self, t: Numeric, h: Numeric,
            y0: Array, y: Array, mu: Array,
            alp: Array, ry: Array, rmu: Array, n_inner: int) \
            -> tuple[Array, Array]:
        mnf = self.man
        abi = self.ambient_integrator

        ay = ry[...]
        amu = rmu[...]

        def cond_fn(carry: tuple[Any, Any, int]) -> bool:
            _, _, i = carry
            return i < n_inner

        def body_fn(carry: tuple[Array, Array, int]) -> tuple[Array, Array, int]:
            ay, amu, i = carry
            amu = rmu
            ay_CpTNTamu = ay - mnf.d_constraint_adj(
                y, amu + mnf.n_func_adj(y, ay))

            ay = ry + mnf.x_n_func(y, ay_CpTNTamu, mu) \
                + h*abi.Kx1_adj(t, h, y0, y, alp, ay_CpTNTamu)
            return ay, amu, i + 1

        ay, amu, _ = lax.while_loop(cond_fn, body_fn, (ay, amu, 0))

        return ay, amu

    @jit(static_argnums=(0,))
    def F_ymu(self, t: Numeric, h: Numeric,
              y0: Array, y: Array,
              mu: Array, alp: Array,
              dy: Array, dmu: Array) -> tuple[list[Array], list[Array]]:
        """ directional derivative of ymu in direction dymu. F_ymu in the paper
        True value y of forward_step is given
        """
        mnf = self.man
        abi = self.ambient_integrator

        # vf, dvfx, dvfa = self.dxa_vector_field(t+h/2, y, alp, dy, dalp)
        diff = y - mnf.n_func(y, mu) - y0 - h*abi.K(t, h, y0, y, alp)
        diff1 = mnf.constraint(y)

        d_diff = dy - mnf.d_n_func(y, dy, mu) - mnf.n_func(y, dmu) \
            - h*abi.Kx1(t, h, y0, y, alp, dy)
        d_diff1 = mnf.d_constraint(y, dy)

        return [diff, diff1], [d_diff, d_diff1]

    @jit(static_argnums=(0,))
    def solve_F_ymu_adj(
            self, tf: Numeric, h: Numeric,
            y0: Array, y: Array, mu: Array,
            alp: Array, ry: Array, rmu: Array,
            n_inner: int) -> tuple[Array, Array]:
        """
        """
        return self.man.kpp_inv_adj(
            y, mu,
            *self.solve_kpp_inv_F_ymu_adj(tf-h, h, y0, y, mu, alp, ry, rmu, n_inner))
