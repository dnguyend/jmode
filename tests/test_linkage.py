import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import random, jvp, grad, lax
from jax.numpy import zeros
from flax import nnx
import optax
from jmode.models.mid_point import MidPoint

from jmode.manifolds.linkage import CircularLinkage, TangentCircularLinkage
from jmode.utils.utils import (grand, make_complement_basis,
                               asym, cyclic_solve)
from jmode.models.linkage_landing import CircularLinkageLanding


jax.config.update("jax_enable_x64", True)


def cz(a):
    return jnp.max(jnp.abs(a))


import jax
import jax.numpy as jnp


@jax.jit
def cyclic_solve_(diag_off, rhs):
    """
    Solve a symmetric cyclic tridiagonal system.

    A =
        [d0   a0   0   ...  c ]
        [a0   d1   a1  ...  0 ]
        [0    a1   d2  ...  0 ]
        [...             ...   ]
        [c    0    0   ... a[n-2]]

    diag : (n,)
    off  : (n,)
        off[:-1] = ordinary off-diagonal
        off[-1]  = cyclic corner c

    rhs : (n,)

    Returns:
        x satisfying A @ x = rhs
    """
    n = diag_off.shape[0]
    c = diag_off[-1, 1]

    # Sherman-Morrison parameter
    gamma = -diag_off[0, 0]

    # Diagonal of ordinary tridiagonal T
    tdiag = diag_off[:, 0].at[0].add(-gamma)
    tdiag = tdiag.at[-1].add(-c * c / gamma)

    # Lower and upper diagonals of T
    dl = jnp.zeros(n).at[1:].set(diag_off[:-1, 1])
    du = jnp.zeros(n).at[:-1].set(diag_off[:-1, 1])

    # u = gamma*e0 + c*e_{n-1}
    u = jnp.zeros(n).at[0].set(gamma).at[-1].set(c)

    # v = e0 + (c/gamma)*e_{n-1}
    v = jnp.zeros(n).at[0].set(1.0).at[-1].set(c / gamma)

    # Solve T y = rhs
    #       T z = u
    # simultaneously.
    # B = jnp.stack((rhs, u), axis=1)

    Y = jax.lax.linalg.tridiagonal_solve(
        dl,
        tdiag,
        du,
        jnp.stack((rhs, u), axis=1),
    )

    y = Y[:, 0]
    z = Y[:, 1]

    # Sherman-Morrison correction
    # numerator = v @ y
    # denominator = 1.0 + v @ z

    return y - z * v.dot(y) / (1.0 + v.dot(z))


@jax.jit(static_argnums=(0,))
def cm1c(self, x):
    n = self.shape[1]

    m = self.mass
    diff = jnp.concatenate([(x[:, :-1] - x[:, 1:]), (x[:, -1:] - x[:, :1])], axis=1)
    mat = jnp.zeros((n, n))
    mat = mat.at[jnp.arange(n), jnp.arange(n)].set(4*(1/jnp.roll(m, -1)+1/m)*jnp.sum(diff**2, axis=0))
    mat = mat.at[jnp.arange(1, n), jnp.arange(n-1)].set(- 4/m[1:]*jnp.sum(diff[:, 1:]*diff[:, :-1], axis=0))
    mat = mat.at[jnp.arange(n-1), jnp.arange(1, n)].set(- 4/m[1:]*jnp.sum(diff[:, :-1]*diff[:, 1:], axis=0))

    # keep
    mat = mat.at[0, -1].set(- 4/m[0]*jnp.sum(diff[:, 0]*diff[:, -1]))        
    mat = mat.at[-1, 0].set(- 4/m[0]*jnp.sum(diff[:, -1]*diff[:, 0]))
    return mat


def test_cyc():
    key = random.PRNGKey(0)

    n1 = 7
    base_point, key = grand(key, (3, n1))
    mass, key = grand(key, (n1,))
    mass = jnp.abs(mass)

    mnf1 = CircularLinkage(base_point, mass)
    mmu, key = grand(key, (n1,))

    print(cz(cyclic_solve(mnf1.cmc_bc(mnf1._base_point), mmu) - jla.solve(cm1c(mnf1, mnf1._base_point), mmu)))
    jla.solve(cm1c(mnf1, mnf1._base_point), mmu)
    cyclic_solve(mnf1.cmc_bc(mnf1._base_point), mmu)


def test():
    key = random.PRNGKey(0)

    n = 7
    base_point, key = grand(key, (3, n))
    mass, key = grand(key, (n,))
    mass = jnp.abs(mass)

    mnf = CircularLinkage(base_point, mass)

    omg, key = grand(key, (3, n))
    omg1, key = grand(key, (3, n))

    print(mnf.constraint(base_point))
    print(jax.jvp(lambda x: mnf.constraint(x), (omg,), (omg1,))[1] - mnf.d_constraint(omg, omg1))

    mu, key = grand(key, (n,))

    
    def d_constraint_adj(self, x, mu):
        ret = jnp.zeros_like(x)
        ret = ret.at[:, 1:-1].set(2*(x[:, 1:-1] - x[:, 2:])*mu[1:-1]
                                  - 2*(x[:, :-2] - x[:, 1:-1])*mu[:-2])
        ret = ret.at[:, -1].set(
            2*(x[:, -1] - x[:, 0])*mu[-1] - 2*(x[:, -2] - x[:, -1])*mu[-2])
        return ret.at[:, 0].set(
            2*(x[:, 0] - x[:, 1])*mu[0]
            - 2*(x[:, -1] - x[:, 0])*mu[-1])

    print(jnp.sum(mnf.d_constraint(omg, omg1)*mu) - jnp.sum(d_constraint_adj(mnf, omg, mu)*omg1))

    def mm(self, x, mu):
        ret1 = self.d_constraint(x, (1/self.mass*self.d_constraint_adj(x, mu)))

        m = self.mass
        
        xi = jnp.zeros_like(x)
        xi = xi.at[:, 1:-1].set(1/m[1:-1]*(2*(x[:, 1:-1] - x[:, 2:])*mu[1:-1]
                                - 2*(x[:, :-2] - x[:, 1:-1])*mu[:-2]))
        xi = xi.at[:, -1].set(
            1/m[-1]*(2*(x[:, -1] - x[:, 0])*mu[-1] - 2*(x[:, -2] - x[:, -1])*mu[-2]))
        xi = xi.at[:, 0].set(
            1/m[0]*(2*(x[:, 0] - x[:, 1])*mu[0]
                    - 2*(x[:, -1] - x[:, 0])*mu[-1]))
        """
                jnp.sum(2*(x[:, 1:-1] - x[:, 2:])*(
                    1/m[1:-1]*(2*(x[:, 1:-1] - x[:, 2:])*mu[1:-1]
                               - 2*(x[:, :-2] - x[:, 1:-1])*mu[:-2])
                    - xi[:, 2:]), axis=0),
        """
        ret2 = jnp.concatenate(
            [
                jnp.array([jnp.sum(2*(x[:, 0] - x[:, 1])*(
                    1/m[0]*(2*(x[:, 0] - x[:, 1])*mu[0]
                            - 2*(x[:, -1] - x[:, 0])*mu[-1])
                    - 1/m[1]*(2*(x[:, 1] - x[:, 2])*mu[1]
                              - 2*(x[:, 0] - x[:, 1])*mu[0])), axis=0)]),
                jnp.sum(2*(x[:, 1:-2] - x[:, 2:-1])*(
                    1/m[1:-2]*(2*(x[:, 1:-2] - x[:, 2:-1])*mu[1:-2]
                               - 2*(x[:, :-3] - x[:, 1:-2])*mu[:-3])
                    - 1/m[2:-1]*(2*(x[:, 2:-1] - x[:, 3:])*mu[2:-1]
                                 - 2*(x[:, 1:-2] - x[:, 2:-1])*mu[1:-2]))
                        , axis=0),
                jnp.array([jnp.sum(2*(x[:, -2] - x[:, -1])*(
                    1/m[-2]*(2*(x[:, -2] - x[:, -1])*mu[-2]
                             - 2*(x[:, -3] - x[:, -2])*mu[-3])
                    - 1/m[-1]*(2*(x[:, -1] - x[:, 0])*mu[-1] - 2*(x[:, -2] - x[:, -1])*mu[-2])))]),
                jnp.array([jnp.sum(2*(x[:, -1] - x[:, 0])*(
                    1/m[-1]*(2*(x[:, -1] - x[:, 0])*mu[-1] - 2*(x[:, -2] - x[:, -1])*mu[-2])
                    - 1/m[0]*(2*(x[:, 0] - x[:, 1])*mu[0]
                              - 2*(x[:, -1] - x[:, 0])*mu[-1])))])])
        print(ret1 - ret2)

    def mm(self, x, mu):
        ret1 = self.d_constraint(x, (1/self.mass*self.d_constraint_adj(x, mu)))
        n = self.shape[1]

        m = self.mass
        diff = jnp.concatenate([(x[:, :-1] - x[:, 1:]), (x[:, -1:] - x[:, :1])], axis=1)
        
        ret2 = jnp.concatenate(
            [
                jnp.array([jnp.sum(
                    4*(1/m[0]+1/m[1])*(x[:, 0] - x[:, 1])*(x[:, 0] - x[:, 1])*mu[0]
                    - 4/m[0]*(x[:, 0] - x[:, 1])*(x[:, -1] - x[:, 0])*mu[-1]
                    - 4/m[1]*(x[:, 0] - x[:, 1])*(x[:, 1] - x[:, 2])*mu[1]
                    , axis=0)]),
                jnp.sum((
                    (1/m[2:-1]+1/m[1:-2])*4*(x[:, 1:-2] - x[:, 2:-1])*(x[:, 1:-2] - x[:, 2:-1])*mu[1:-2]
                    - 1/m[1:-2]*4*(x[:, 1:-2] - x[:, 2:-1])*(x[:, :-3] - x[:, 1:-2])*mu[:-3]
                    - 1/m[2:-1]*4*(x[:, 1:-2] - x[:, 2:-1])*(x[:, 2:-1] - x[:, 3:])*mu[2:-1]
                ), axis=0),
                jnp.array([jnp.sum((
                    (1/m[-1]+1/m[-2])*4*(x[:, -2] - x[:, -1])*(x[:, -2] - x[:, -1])*mu[-2]
                    - 1/m[-2]*4*(x[:, -2] - x[:, -1])*(x[:, -3] - x[:, -2])*mu[-3]
                    - 1/m[-1]*4*(x[:, -2] - x[:, -1])*(x[:, -1] - x[:, 0])*mu[-1]
                ))]),
                jnp.array([jnp.sum((
                    (1/m[0]+1/m[-1])*4*(x[:, -1] - x[:, 0])*(x[:, -1] - x[:, 0])*mu[-1]
                    - 1/m[-1]*4*(x[:, -1] - x[:, 0])*(x[:, -2] - x[:, -1])*mu[-2]
                    - 1/m[0]*4*(x[:, -1] - x[:, 0])*(x[:, 0] - x[:, 1])*mu[0]
                ))])
            ])
        print(cz(ret1 - ret2))
        mat = jnp.zeros((n, n))
        mat = mat.at[0, 0].set(4*(1/m[0]+1/m[1])*jnp.sum(diff[:, 0]**2))
        mat = mat.at[0, -1].set(- 4/m[0]*jnp.sum(diff[:, 0]*diff[:, -1]))
        mat = mat.at[0, 1].set(- 4/m[1]*jnp.sum(diff[:, 0]*diff[:, 1]))

        val0 = jnp.sum((
                    (1/m[2:-1]+1/m[1:-2])*4*(x[:, 1:-2] - x[:, 2:-1])*(x[:, 1:-2] - x[:, 2:-1])*mu[1:-2]
                    - 1/m[1:-2]*4*(x[:, 1:-2] - x[:, 2:-1])*(x[:, :-3] - x[:, 1:-2])*mu[:-3]
                    - 1/m[2:-1]*4*(x[:, 1:-2] - x[:, 2:-1])*(x[:, 2:-1] - x[:, 3:])*mu[2:-1]
        ), axis=0),
        """
        mat = mat.at[1:-2, 1:-2].set(
            4*(1/m[2:-1]+1/m[1:-2])*jnp.sum((x[:, 1:-2] - x[:, 2:-1])*(x[:, 1:-2] - x[:, 2:-1]), axis=0))
        mat = mat.at[1:-2, :-3].set(
            - 4*1/m[1:-2]*jnp.sum((x[:, 1:-2] - x[:, 2:-1])*(x[:, :-3] - x[:, 1:-2]), axis=0))
        mat = mat.at[1:-2, 2:-1].set(
            - 4*1/m[2:-1]*jnp.sum((x[:, 1:-2] - x[:, 2:-1])*(x[:, 2:-1] - x[:, 3:]), axis=0))
        """
        mat = mat.at[jnp.arange(1, n-2), jnp.arange(1, n-2)].set((1/m[2:-1]+1/m[1:-2])*4*jnp.sum((x[:, 1:-2] - x[:, 2:-1])*(x[:, 1:-2] - x[:, 2:-1]), axis=0))
        mat = mat.at[jnp.arange(1, n-2), jnp.arange(n-3)].set(- 1/m[1:-2]*4*jnp.sum((x[:, 1:-2] - x[:, 2:-1])*(x[:, :-3] - x[:, 1:-2]), axis=0))
        mat = mat.at[jnp.arange(1, n-2), jnp.arange(2, n-1)].set(- 1/m[2:-1]*4*jnp.sum((x[:, 1:-2] - x[:, 2:-1])*(x[:, 2:-1] - x[:, 3:]), axis=0))

        # val1 = mat[1:-2, :]@mu
        val1 = 0
        val1 += 4*(1/m[2:-1]+1/m[1:-2])*mu[1:-2]*jnp.sum((x[:, 1:-2] - x[:, 2:-1])*(x[:, 1:-2] - x[:, 2:-1]), axis=0)
        val1 += - 4/m[1:-2]*mu[:-3]*jnp.sum((x[:, 1:-2] - x[:, 2:-1])*(x[:, :-3] - x[:, 1:-2]), axis=0)
        val1 += - 4/m[2:-1]*mu[2:-1]*jnp.sum((x[:, 1:-2] - x[:, 2:-1])*(x[:, 2:-1] - x[:, 3:]), axis=0)

        print(val0)
        print(val1)
        

        mat = mat.at[-2, -2].set(4*(1/m[-1]+1/m[-2])*jnp.sum(diff[:, -2]**2))
        mat = mat.at[-2, -3].set(- 4/m[-2]*jnp.sum(diff[:, -2]*diff[:, -3]))
        mat = mat.at[-2, -1].set(- 4/m[-1]*jnp.sum(diff[:, -2]*diff[:, -1]))

        mat = mat.at[-1, -1].set(4*(1/m[0]+1/m[-1])*jnp.sum(diff[:, -1]**2))
        mat = mat.at[-1, -2].set(- 4/m[-1]*jnp.sum(diff[:, -1]*diff[:, -2]))
        mat = mat.at[-1, 0].set(- 4/m[0]*jnp.sum(diff[:, -1]*diff[:, 0]))

        ret2a = mat@mu
        # print(ret2a)
        print(ret1 - ret2a)


    def mm(self, x, mu):
        ret1 = self.d_constraint(x, (1/self.mass*self.d_constraint_adj(x, mu)))
        n = self.shape[1]

        m = self.mass
        diff = jnp.concatenate([(x[:, :-1] - x[:, 1:]), (x[:, -1:] - x[:, :1])], axis=1)
        mat = jnp.zeros((n, n))
        mat = mat.at[0, 0].set(4*(1/m[0]+1/m[1])*jnp.sum(diff[:, 0]**2))
        mat = mat.at[0, -1].set(- 4/m[0]*jnp.sum(diff[:, 0]*diff[:, -1]))
        mat = mat.at[0, 1].set(- 4/m[1]*jnp.sum(diff[:, 0]*diff[:, 1]))

        mat = mat.at[jnp.arange(1, n-2), jnp.arange(1, n-2)].set((1/m[2:-1]+1/m[1:-2])*4*jnp.sum(diff[:, 1:-2]*diff[:, 1:-2], axis=0))
        mat = mat.at[jnp.arange(1, n-2), jnp.arange(n-3)].set(- 1/m[1:-2]*4*jnp.sum(diff[:, 1:-2]*diff[:, :-3], axis=0))
        mat = mat.at[jnp.arange(1, n-2), jnp.arange(2, n-1)].set(- 1/m[2:-1]*4*jnp.sum(diff[:, 1:-2]*diff[:, 2:-1], axis=0))

        mat = mat.at[-2, -2].set(4*(1/m[-1]+1/m[-2])*jnp.sum(diff[:, -2]**2))
        mat = mat.at[-2, -3].set(- 4/m[-2]*jnp.sum(diff[:, -2]*diff[:, -3]))
        mat = mat.at[-2, -1].set(- 4/m[-1]*jnp.sum(diff[:, -2]*diff[:, -1]))

        mat = mat.at[-1, -1].set(4*(1/m[0]+1/m[-1])*jnp.sum(diff[:, -1]**2))
        mat = mat.at[-1, -2].set(- 4/m[-1]*jnp.sum(diff[:, -1]*diff[:, -2]))
        mat = mat.at[-1, 0].set(- 4/m[0]*jnp.sum(diff[:, -1]*diff[:, 0]))

        ret2a = mat@mu
        print(ret1 - ret2a)

    def mm(self, x, mu):
        ret1 = self.d_constraint(x, (1/self.mass*self.d_constraint_adj(x, mu)))
        n = self.shape[1]

        m = self.mass
        diff = jnp.concatenate([(x[:, :-1] - x[:, 1:]), (x[:, -1:] - x[:, :1])], axis=1)
        mat = jnp.zeros((n, n))
        mat = mat.at[0, 0].set(4*(1/m[0]+1/m[1])*jnp.sum(diff[:, 0]**2))
        mat = mat.at[0, -1].set(- 4/m[0]*jnp.sum(diff[:, 0]*diff[:, -1]))
        mat = mat.at[0, 1].set(- 4/m[1]*jnp.sum(diff[:, 0]*diff[:, 1]))

        mat = mat.at[jnp.arange(1, n-1), jnp.arange(1, n-1)].set((1/m[2:]+1/m[1:-1])*4*jnp.sum(diff[:, 1:-1]*diff[:, 1:-1], axis=0))
        mat = mat.at[jnp.arange(1, n-1), jnp.arange(n-2)].set(- 1/m[1:-1]*4*jnp.sum(diff[:, 1:-1]*diff[:, :-2], axis=0))
        mat = mat.at[jnp.arange(1, n-1), jnp.arange(2, n)].set(- 1/m[2:]*4*jnp.sum(diff[:, 1:-1]*diff[:, 2:], axis=0))

        mat = mat.at[-1, -1].set(4*(1/m[0]+1/m[-1])*jnp.sum(diff[:, -1]**2))
        mat = mat.at[-1, -2].set(- 4/m[-1]*jnp.sum(diff[:, -1]*diff[:, -2]))
        mat = mat.at[-1, 0].set(- 4/m[0]*jnp.sum(diff[:, -1]*diff[:, 0]))

        ret2a = mat@mu
        print(ret1 - ret2a)
        
    def mm(self, x, mu):
        ret1 = self.d_constraint(x, (1/self.mass*self.d_constraint_adj(x, mu)))
        n = self.shape[1]

        m = self.mass
        diff = jnp.concatenate([(x[:, :-1] - x[:, 1:]), (x[:, -1:] - x[:, :1])], axis=1)
        mat = jnp.zeros((n, n))
        mat = mat.at[jnp.arange(n), jnp.arange(n)].set(4*(1/jnp.roll(m, -1)+1/m)*jnp.sum(diff**2, axis=0))
        mat = mat.at[jnp.arange(1, n), jnp.arange(n-1)].set(- 4/m[1:]*jnp.sum(diff[:, 1:]*diff[:, :-1], axis=0))
        mat = mat.at[jnp.arange(n-1), jnp.arange(1, n)].set(- 4/m[1:]*jnp.sum(diff[:, :-1]*diff[:, 1:], axis=0))

        # keep
        mat = mat.at[0, -1].set(- 4/m[0]*jnp.sum(diff[:, 0]*diff[:, -1]))        
        mat = mat.at[-1, 0].set(- 4/m[0]*jnp.sum(diff[:, -1]*diff[:, 0]))

        ret2a = mat@mu
        print(ret1 - ret2a)
        

    mm(mnf, omg, mu)

    @jax.jit(static_argnums=(0,))
    def cm1c_mult(self, x, mu):
        m = self.mass
        diff = x - jnp.roll(x, -1, axis=1)

        diag = 4.0 * (1.0 / jnp.roll(m, -1) + 1.0 / m) * jnp.sum(diff**2, axis=0)
        off = -4.0 * jnp.sum(diff * jnp.roll(diff, 1, axis=1), axis=0) / m

        return diag * mu + jnp.roll(off*mu, -1) + off*jnp.roll(mu, 1)


    ret1 = mnf.d_constraint(omg, (1/mnf.mass*mnf.d_constraint_adj(omg, mu)))
    ret2 = cm1c(mnf, omg)@mu
    ret2a = cm1c_mult(mnf, omg, mu)
    print(ret1 - ret2)
    print(ret1 - ret2a)


    print(jax.jvp(lambda x: cm1c(mnf, x)@mu, (omg,), (omg1,))[1]
          - mnf.d_cm1c_mult(omg, omg1, mu))
    
    # not used dont test
    def cmc_abc(self, x):
        m = self.mass
        diff = jnp.concatenate([(x[:, :-1] - x[:, 1:]), (x[:, -1:] - x[:, :1])], axis=1)

        b = 4*(1/jnp.roll(m, -1)+1/m)*jnp.sum(diff**2, axis=0)

        a = jnp.concatenate(
            [jnp.array([- 4/m[0]*jnp.sum(diff[:, 0]*diff[:, -1])]),
             - 4/m[1:]*jnp.sum(diff[:, 1:]*diff[:, :-1], axis=0)])
        c = jnp.append(- 4/m[1:]*jnp.sum(diff[:, :-1]*diff[:, 1:], axis=0),
                       - 4/m[0]*jnp.sum(diff[:, -1]*diff[:, 0]))

        # keep
        return b, c

    def cmc_bc(self, x):
        m = self.mass
        diff = x - jnp.roll(x, -1, axis=1)
        
        # diff = jnp.concatenate([(x[:, :-1] - x[:, 1:]), (x[:, -1:] - x[:, :1])], axis=1)

        b = 4*(1/jnp.roll(m, -1)+1/m)*jnp.sum(diff**2, axis=0)
        # c = jnp.append(- 4/m[1:]*jnp.sum(diff[:, :-1]*diff[:, 1:], axis=0),
        #               - 4/m[0]*jnp.sum(diff[:, -1]*diff[:, 0]))
        # c = -4.0 * jnp.roll(jnp.sum(diff * jnp.roll(diff, 1, axis=1), axis=0) / m, -1)
        c = -4.0 * jnp.sum(diff * jnp.roll(diff, -1, axis=1), axis=0) / jnp.roll(m, -1)

        return b, c
    
    di, odi = cmc_bc(mnf, omg)
    dd, key = grand(key, (n,))


    # print(cm1c(mnf, omg)@cyclic_thomas(dd, *abc) - dd)
    print(cz(cm1c(mnf, omg)@cyclic_thomas(di, odi, dd) - dd))

    def aff_proj(self, x, omg):
        m = self.mass
        b, c = cmc_bc(self, x)
        return omg - 1/m*self.d_constraint_adj(x, cyclic_thomas(b, c, self.d_constraint(x, omg)))

    pomg1 = mnf.aff_proj(base_point, omg1)

    print(mnf.d_constraint(base_point, pomg1))
    mnf.n_func(base_point, mu)
    print(cz(omg1 - mnf.n_func(base_point, mnf.d_constraint(base_point, omg1)) - pomg1))

    print(jnp.sum(mnf.n_func(base_point, mu)*omg1)-jnp.sum(mnf.n_func_adj(base_point, omg1)*mu))
    

    def dd_constraint(self, x, xi, omg):
        return jnp.append(
            jnp.sum(2*(xi[:, :-1] - xi[:, 1:])*(omg[:, :-1] - omg[:, 1:]), axis=0),
            jnp.sum(2*(xi[:, -1] - xi[:, 0])*(omg[:, -1] - omg[:, 0])))

    def x_dd_constraint_dev(self, x, xi, omg, mu):
        ret1 = jnp.sum(2*xi[:, :-1]*(omg[:, :-1] - omg[:, 1:])*mu[:-1][None, :]) \
            - jnp.sum(2*xi[:, 1:]*(omg[:, :-1] - omg[:, 1:])*mu[:-1][None, :]) \
            + jnp.sum(2*xi[:, -1]*(omg[:, -1] - omg[:, 0])*mu[-1]) \
            - jnp.sum(2*xi[:, 0]*(omg[:, -1] - omg[:, 0])*mu[-1])

        delta = omg - jnp.roll(omg, -1, axis=1)

        # Contribution to xi[:, j] from the edge starting at j
        edge = 2.0 * delta * mu[None, :]

        ret1a = edge - jnp.roll(edge, 1, axis=1)
        
        print(ret1)
        print(jnp.sum(ret1a*xi))
    

    def x_dd_constraint(self, x, omg, mu):
        edge = 2.0 * (omg - jnp.roll(omg, -1, axis=1)) * mu[None, :]
        return edge - jnp.roll(edge, 1, axis=1)

    print(jnp.sum(x_dd_constraint(mnf, base_point, omg, mu)*pomg1))
    print(jnp.sum(dd_constraint(mnf, base_point, pomg1, omg)*mu))

    def dev(self, y, pp, mu):
        m = self.mass
        b, c = cmc_bc(self, y)
        ctbcmu = cyclic_thomas(b, c, mu)
        # print(ctbcmu)
        val1 = jax.grad(lambda xi: jax.jvp(lambda y: self.inner_ambient(self.n_func(y, mu), pp), (y,), (xi,))[1])(jnp.zeros_like(pp))
        val2 = jax.grad(
            lambda xi:
            - jnp.sum(
                jax.jvp(lambda y: cm1c(self, y), (y,), (xi,))[1]@ctbcmu@cyclic_thomas(b, c, self.d_constraint(y, 1/self.mass*pp)).T)
            + jnp.sum(xi*x_dd_constraint(self, y, 1/self.mass*pp, ctbcmu))
        )(jnp.zeros_like(pp))
        # ss = cyclic_thomas(b, c, self.d_constraint(y, 1/self.mass*pp))@ctbcmu
        ss = ctbcmu[:, None]@cyclic_thomas(b, c, self.d_constraint(y, 1/m*pp))[None, :]
        ctdcon = cyclic_thomas(b, c, self.d_constraint(y, 1/m*pp))

        val2 = jax.grad(
            lambda xi:
            - jnp.trace(
                jax.jvp(lambda y: cm1c(self, y), (y,), (xi,))[1]@ss)
        )(jnp.zeros_like(pp)) \
        + x_dd_constraint(self, y, 1/self.mass*pp, ctbcmu)

        val2 = jax.grad(
            lambda y: - jnp.sum(ctdcon*(cm1c(self, y)@ctbcmu)))(y) \
            + x_dd_constraint(self, y, 1/self.mass*pp, ctbcmu)
        
        print(val1)
        print(val2)
        print(cz(val1-val2))

    dev(mnf, base_point, omg1, mu)

    def cm1c_v1_v2_grad(self, x, v1, v2):
        """
        Explicitly computes

            grad_x [v1.T @ cm1c(m, x) @ v2]

        where:
            x  : (n1, n2)
            m  : (n2,)
            v1 : (n2,)
            v2 : (n2,)

        Returns:
            gradient with shape (n1, n2)
        """
        m = self.mass
        # d_j = x_j - x_{j+1}, cyclically
        d = x - jnp.roll(x, -1, axis=1)

        # a_j appearing in the diagonal
        a = 1.0 / jnp.roll(m, -1) + 1.0 / m

        # v1_j * v2_j
        q = v1 * v2

        # coefficient of the off-diagonal element associated
        # with the edge (j-1,j)
        r = (
            jnp.roll(v1, 1) * v2
            + v1 * jnp.roll(v2, 1)
        )

        # derivative with respect to d_j
        h = (
            8.0 * a[None, :] * q[None, :] * d
            - 4.0 * (r / m)[None, :] * jnp.roll(d, 1, axis=1)
            - 4.0 * jnp.roll(r / m, -1)[None, :] * jnp.roll(d, -1, axis=1)
        )

        # d_j = x_j - x_{j+1}
        # => grad_x[j] = h_j - h_{j-1}
        return h - jnp.roll(h, 1, axis=1)    
         
    def d_nfunc_adj(self, y, pp, mu):
        m = self.mass
        b, c = cmc_bc(self, y)
        ctbcmu = cyclic_thomas(b, c, mu)
        ctdcon = cyclic_thomas(b, c, self.d_constraint(y, 1/m*pp))

        return - cm1c_v1_v2_grad(self, y, ctbcmu, ctdcon) \
            + x_dd_constraint(self, y, 1/self.mass*pp, ctbcmu)

    
    print(jnp.sum(mnf.d_n_func(base_point, pomg1, mu)*omg))
    print(jnp.sum(mnf.d_n_func_adj(base_point, omg, mu)*pomg1))


    qq = base_point + .4*omg
    yy = mnf.approx_nearest(qq, n_iter=15)
    print(mnf.constraint(yy))
                                     
    yy1, key = mnf.rand_point(key)


    def rand_point(self, key, tol=1e-9, explore=.5):
        y = self._base_point[...]
        while True:
            tmp, key = self.rand_ambient(key)
            y = self.approx_nearest(self._base_point + explore*tmp)
            if jnp.max(self.constraint(y)) < tol:
                return y, key
        
    yy, key = mnf.rand_point(key, tol=1e-10)
    print(mnf.constraint(yy))

    yy, key = mnf.rand_point(key, tol=1e-10, explore=1.)
    print(mnf.constraint(yy))
    

    xi, key = mnf.rand_vec(key, yy)
    print(mnf.d_constraint(yy, xi))

    def dd_constraint_adj(self, x, xi, a):
        ret = jnp.zeros_like(x)
        ret = ret.at[:, 1:-1].set(2*(xi[:, 1:-1] - xi[:, 2:])*a[1:-1]
                                  - 2*(xi[:, :-2] - xi[:, 1:-1])*a[:-2])
        ret = ret.at[:, -1].set(
            2*(xi[:, -1] - xi[:, 0])*a[-1] - 2*(xi[:, -2] - xi[:, -1])*a[-2])
        return ret.at[:, 0].set(
            2*(xi[:, 0] - xi[:, 1])*a[0]
            - 2*(xi[:, -1] - xi[:, 0])*a[-1])

    print(jax.jvp(lambda x: mnf.d_constraint_adj(x, mu), (yy,), (xi,))[1]
          - dd_constraint_adj(mnf, yy, xi, mu))
    

    print(cz(
        mnf.d_aff_proj(yy, xi, omg) -
        jax.jvp(lambda x: mnf.aff_proj(x, omg), (yy,), (xi,))[1]))
                    

    def x_aff_proj_dev(self, x, pp, omg, xi):
        """ jax.grad(lambda x: self.inner_ambient(self.aff_proj(x, omg), pp))(x)
        """
        m = self.mass
        b, c = self.cmc_bc(x)
        
        ret1 = jnp.sum(self.d_aff_proj(x, xi, omg)*pp)
        
        ctdc = cyclic_thomas(b, c, self.d_constraint(x, omg))
        ct1mpp = cyclic_thomas(b, c, self.d_constraint(x, 1/m*pp))
        retx = - self.x_dd_constraint(x, 1/m*pp, ctdc) \
            + self.cm1c_v1_v2_grad(x, ctdc, ct1mpp) \
            - self.x_dd_constraint(x,  omg, ct1mpp)
        
        ret2 = - jnp.sum(xi*self.x_dd_constraint(x, 1/m*pp, ctdc)) \
            + jnp.sum(xi*self.cm1c_v1_v2_grad(x, ctdc, ct1mpp)) \
            - jnp.sum(xi*self.x_dd_constraint(x,  omg, ct1mpp))
        ret2 = jnp.sum(xi*retx)
        
        print(ret1)
        print(ret2)
    x_aff_proj_dev(mnf, yy, omg1, omg, xi)

    def x_aff_proj(self, x, pp, omg):
        """ jax.grad(lambda x: self.inner_ambient(self.aff_proj(x, omg), pp))(x)
        """
        m = self.mass
        b, c = self.cmc_bc(x)
        
        ctdc = cyclic_thomas(b, c, self.d_constraint(x, omg))
        ct1mpp = cyclic_thomas(b, c, self.d_constraint(x, 1/m*pp))
        return - self.x_dd_constraint(x, 1/m*pp, ctdc) \
            + self.cm1c_v1_v2_grad(x, ctdc, ct1mpp) \
            - self.x_dd_constraint(x,  omg, ct1mpp)
    
    # print(jnp.sum(mnf.d_aff_proj(yy, xi, omg)*omg1))
    print(x_aff_proj(mnf, yy, omg1, omg) - mnf.x_aff_proj(yy, omg1, omg))

    
    print(jax.jvp(lambda y: mnf.n_func_adj(y, omg), (yy,), (omg1,))[1]
          - mnf.d_n_func_adj(yy, omg1, omg))

def test_tangent():
    pass
    

def compareSim():
    n = 5
    key = random.PRNGKey(0)
    n = 7
    base_point, key = grand(key, (3, n))
    mass, key = grand(key, (n,))
    mass = jnp.abs(mass)

    # mnf = CircularLinkage(base_point, mass)
    tmnf = TangentCircularLinkage(base_point, mass)

    t0 = 0.
    t_final = .5
    n_div = 50

    h = t_final/n_div
    n_inner = 10
    
    a_drift_0, key = grand(key, (3, n))
    a_drift_1, key = grand(key, (3, n))
    a_x, key = grand(key, (3, n))
    alp = jnp.abs(jnp.concatenate([a_drift_0, a_drift_1, a_x]))
    dalp, key = grand(key, alp.shape)

    # params = alp, t_final, n_div

    x0, key = tmnf.base.rand_point(key)
    xT, key = tmnf.base.rand_point(key)
    xi0, key = tmnf.base.rand_vec(key, x0)
    b0, key = tmnf.base.rand_ambient(key)

    ab, key = grand(key, (2, n))

    cll_ode = CircularLinkageLanding(
        tmnf, MidPoint, static_pars=(x0, xi0, b0))

    xv, key = tmnf.rand_point(key)
    dw, key = grand(key, xv.shape)
    dw1, key = grand(key, xv.shape)
    
    print(cz(tmnf.constraint(xv)))
    print(tmnf.constraint(dw))
    print(cz(tmnf.d_constraint(xv, dw) - jax.jvp(lambda omgv: tmnf.constraint(omgv), (xv,), (dw,))[1]))
    print(
        jnp.sum(tmnf.d_constraint(xv, dw)*ab) - jnp.sum(tmnf.d_constraint_adj(xv, ab)*dw))

    print(cz(tmnf.d_constraint(xv, tmnf.n_func(xv, ab)) - ab))

    print(jnp.sum(tmnf.n_func_adj(xv, dw)*ab))
    print(jnp.sum(tmnf.n_func(xv, ab)*dw))

    print(cz(
        tmnf.x_n_func_adj(xv, dw, ab) -
        jax.grad(lambda xv: tmnf.inner_ambient(tmnf.n_func(xv, ab), dw))(xv)))

    xiv = tmnf.aff_proj(xv, dw)
    print(cz(tmnf.d_constraint(xv, xiv)))

    ppxv = tmnf.aff_proj_T(xv, dw1)
    
    print(jnp.sum(tmnf.aff_proj(xv, dw)*dw1))
    print(jnp.sum(tmnf.aff_proj_T(xv, dw1)*dw))
    
    v1 = jax.grad(lambda xv: jnp.sum(tmnf.aff_proj(xv, dw)*dw1))(xv)
    
    print(tmnf.x_aff_proj(xv, dw1, dw) - v1)

    
    vf = cll_ode.vector_field(0., xv, alp)
    print(cz(cll_ode.man.aff_proj(xv, vf) - vf))

    def forward_step(self, t, h, y0, y, mu, alp, n_iters):
        man = self.man
        abi = self.ambient_integrator

        def body_fn(_, carry):
            y, mu = carry
            diff = y - man.n_func(y, mu) - y0 - h * abi.K(t, h, y0, y, alp)
            diff1 = man.constraint(y)
            dmu = man.d_constraint(y, diff) - diff1
            dy = -diff + man.n_func(y, dmu)
            # print(diff)
            # print(diff1)            
            return y + dy, mu + dmu

        # y, mu = jax.lax.fori_loop(0, n_iters, body_fn, (y, mu))
        for i in range(n_iters):
            y, mu = body_fn(i, (y, mu))
        return y, mu

    ysolve, musolve = forward_step(cll_ode, t0, h, xv, xv.copy(),
                                   jnp.zeros((2, n)),
                                   alp, 10)
    
    ysolve, musolve = cll_ode.forward_step(t0, h, xv, xv.copy(),
                                           jnp.zeros((2, n)),
                                           alp, 10)
    xv0, musolve_0 = cll_ode.backward_step(
        t0+h, h, ysolve.copy(), ysolve, jnp.zeros((2, n)), alp, 10)

    print(cz(xv0 - xv))

    # check:
    print((ysolve - xv)/h)
    print(cll_ode.vector_field(t0, xv, alp))
    
    print(cll_ode.da_x_0(alp, dalp) -
          jax.jvp(lambda alp: cll_ode.x_0(alp), (alp,), (dalp,))[1])

    print(jax.grad(lambda alp: jnp.sum(cll_ode.x_0(alp)*dw))(alp) \
          - cll_ode.da_x_0_T(alp, dw))

    ret = cll_ode.dxa_vector_field(t0, xv, alp, dw, dalp)
    print(ret[1] -
          jax.jvp(lambda xv: cll_ode.vector_field(t0, xv, alp), (xv,), (dw,))[1])

    print(ret[2] -
          jax.jvp(lambda alp: cll_ode.vector_field(t0, xv, alp), (alp,), (dalp,))[1])


    print(jax.grad(lambda xv: cll_ode.man.inner_ambient(
        cll_ode.vector_field(t0, xv, alp), dw))(xv)
          - cll_ode.partial_x_vector_field_adjoint(t0, xv, alp, dw))

    print(cll_ode.da_vector_field_adjoint(t_final, xv, alp, dw)
          - jax.grad(lambda alp: cll_ode.man.inner_ambient(
              cll_ode.vector_field(t_final, xv, alp), dw))(alp))
    
    
    # try to integrate.
    # 3 parameters, a_0, a_1, a_x

    a_drift_0, key = grand(key, (3, n))
    a_drift_1, key = grand(key, (3, n))
    a_x, key = grand(key, (3, n))
    alp = jnp.abs(jnp.concatenate([a_drift_0, a_drift_1, a_x]))
    dalp, key = grand(key, alp.shape)
    
    extra_cfg = (t0, t_final, n_div, n_inner)
    d = 3
    i_ret = cll_ode.integrate(
        alp,
        None,
        lambda t, w, alp: (jnp.sum((w[:d, :] - xT)**2 + w[d:, :]**2),
                           jnp.vstack([2*(w[:d, :] - xT), 2*w[d:, :]]),
                           jnp.zeros_like(alp)),
        extra_cfg)

    dlt = 1e-5

    i_ret1 = cll_ode.integrate(
        alp+dlt*dalp,
        None,
        lambda t, w, alp: (jnp.sum((w[:d, :] - xT)**2 + w[d:, :]**2),
                           jnp.vstack([2*(w[:d, :] - xT), 2*w[d:, :]]),
                           jnp.zeros_like(alp)),
        extra_cfg)

    print((i_ret1[-1] - i_ret[-1])/dlt)
    
    jvp_ret = jax.jvp(lambda alp: cll_ode.integrate(
        alp,
        None,
        lambda t, w, alp: (jnp.sum((w[:d, :] - xT)**2 + w[d:, :]**2),
                           jnp.vstack([2*(w[:d, :] - xT), 2*w[d:, :]]),
                           jnp.zeros_like(alp)),
        extra_cfg), (alp,), (dalp,))[1]
    print(jvp_ret)

    
    aret = cll_ode.adjoint_gradient(
        alp,
        None,
        lambda t, w, alp: (jnp.sum((w[:d, :] - xT)**2 + w[d:, :]**2),
                           jnp.vstack([2*(w[:d, :] - xT), 2*w[d:, :]]),
                           jnp.zeros_like(alp)),
        extra_cfg)

    print(jnp.sum(aret[-1]*dalp))

    # problem: v has two parts, v_x and v_b of same size
    # f
    aa, key = grand(key, (6, n))
    da, key = grand(key, (6, n))    

    def euclidean_dist_cost(a):
        # alpha is supplied through
        # ab*(t_f - t)/(t_f - t0)
        
        d = a.shape[0] // 2
        a0, a1, ax = t_final/(t_final-t0)*a[:d, :], -1/(t_final-t0)*a[:d, :], a[d:, :]

        @jax.jit
        def fun(t, w, al):
            return jnp.sum((w[:d, :] - xT)**2 + w[d:, :]**2), \
                jnp.vstack([2*(w[:d, :] - xT), 2*w[d:, :]]), \
                jnp.zeros_like(alp)
        
        ret = cll_ode.adjoint_gradient(
            jnp.concatenate([a0, a1, ax], axis=0),
            None,
            fun,
            extra_cfg)
        return ret[4], jnp.concatenate([
            t_final/(t_final-t0)*ret[9][:d, :] - 1/(t_final-t0)*ret[9][d:2*d, :],
            ret[9][2*d:, :]], axis=0)

    ret0 = euclidean_dist_cost(aa)
    ret1 = euclidean_dist_cost(aa+dlt*da)
    print((ret1[0]-ret0[0])/dlt)
    print(jax.jvp(lambda a: euclidean_dist_cost(a)[0], (aa,), (da,))[1])
    print(jnp.sum(ret0[1]*da))

    # def hyperj(omg, hyper_param):
    optimizer = optax.adam(learning_rate=0.3)
    opt_state = optimizer.init(aa)

    # 4. Create a value-and-gradient function using JAX
    # grad_fn = jax.value_and_grad(euclidean_dist_cost)

    @jax.jit
    def proj_ax(aa):
        d = aa.shape[0]//2
        return jnp.vstack([aa[:d, :], cll_ode.man.base.aff_proj(cll_ode.x_0_base, aa[d:, :])])

    params = proj_ax(aa)
    
    # 5. Run the training loop
    for step in range(100):
        # Compute loss value and gradients simultaneously
        loss_val, grads = euclidean_dist_cost(params)

        # Update optimizer state and get parameter updates
        updates, opt_state = optimizer.update(grads, opt_state, params)

        # Apply updates to get new parameters
        params = optax.apply_updates(params, updates)
        params = proj_ax(params)
        
        if step % 20 == 0:
            print(f"Step {step}: loss = {loss_val:.4f}")

    print("Trained params:", params)
    print(f"Step {step}: loss = {loss_val:.4f}")

    optimizer = optax.adam(learning_rate=0.5)
    opt_state = optimizer.init(proj_ax(params))

    # 5. Run the training loop
    for step in range(200):
        # Compute loss value and gradients simultaneously
        loss_val, grads = euclidean_dist_cost(params)

        # Update optimizer state and get parameter updates
        updates, opt_state = optimizer.update(grads, opt_state, params)

        # Apply updates to get new parameters
        params = optax.apply_updates(params, updates)
        params = proj_ax(params)
        
        if step % 20 == 0:
            print(f"Step {step}: loss = {loss_val:.4f}")
            
    print("Trained params:", params)
    print(f"Step {step}: loss = {loss_val:.4f}")


def compareSimBig():
    key = random.PRNGKey(0)
    n = 20
    base_point, key = grand(key, (3, n))
    mass, key = grand(key, (n,))
    mass = jnp.abs(mass)

    # mnf = CircularLinkage(base_point, mass)
    tmnf = TangentCircularLinkage(base_point, mass)

    t0 = 0.
    t_final = .5
    n_div = 50

    h = t_final/n_div
    n_inner = 10
    
    a_drift_0, key = grand(key, (3, n))
    a_drift_1, key = grand(key, (3, n))
    a_x, key = grand(key, (3, n))
    alp = jnp.abs(jnp.concatenate([a_drift_0, a_drift_1, a_x]))
    dalp, key = grand(key, alp.shape)

    x0, key = tmnf.base.rand_point(key)

    xT, key = tmnf.base.rand_point(key)
    xi0, key = tmnf.base.rand_vec(key, x0)
    xi_test, key = tmnf.base.rand_vec(key, x0)
    
    b0, key = tmnf.base.rand_ambient(key)
    
    cll_ode = CircularLinkageLanding(
        tmnf, MidPoint, static_pars=(x0, xi0, b0))
    
    # try to integrate.
    # 3 parameters, a_0, a_1, a_x

    a_drift_0, key = grand(key, (3, n))
    a_drift_1, key = grand(key, (3, n))
    a_x, key = grand(key, (3, n))
    alp = jnp.abs(jnp.concatenate([a_drift_0, a_drift_1, a_x]))
    dalp, key = grand(key, alp.shape)
    
    extra_cfg = (t0, t_final, n_div, n_inner)
    d = 3
    xA, key = tmnf.base.rand_ambient(key)
    xA += 10.
    ctest_ode = CircularLinkageLanding(
        tmnf, MidPoint, static_pars=(x0, xi_test, b0))
    
    i_test = ctest_ode.integrate(
        alp,
        None,
        lambda t, w, alp: (jnp.sum(w[d:, :]**2),
                           jnp.vstack([jnp.zeros_like(w[:d, :]), 2*w[d:, :]]),
                           jnp.zeros_like(alp)),
        extra_cfg)

    print(cz(cll_ode.man.constraint(i_test[0])))
    dlt = 1e-5

    i_ret = cll_ode.integrate(
        alp,
        None,
        lambda t, w, alp: (jnp.sum((w[:d, :] - xT)**2 + w[d:, :]**2),
                           jnp.vstack([2*(w[:d, :] - xT), 2*w[d:, :]]),
                           jnp.zeros_like(alp)),
        extra_cfg)

    
    i_ret1 = cll_ode.integrate(
        alp+dlt*dalp,
        None,
        lambda t, w, alp: (jnp.sum((w[:d, :] - xT)**2 + w[d:, :]**2),
                           jnp.vstack([2*(w[:d, :] - xT), 2*w[d:, :]]),
                           jnp.zeros_like(alp)),
        extra_cfg)

    print((i_ret1[-1] - i_ret[-1])/dlt)
    
    jvp_ret = jax.jvp(lambda alp: cll_ode.integrate(
        alp,
        None,
        lambda t, w, alp: (jnp.sum((w[:d, :] - xT)**2 + w[d:, :]**2),
                           jnp.vstack([2*(w[:d, :] - xT), 2*w[d:, :]]),
                           jnp.zeros_like(alp)),
        extra_cfg), (alp,), (dalp,))[1]
    print(jvp_ret)
    aret = cll_ode.adjoint_gradient(
        alp,
        None,
        lambda t, w, alp: (jnp.sum((w[:d, :] - xT)**2 + w[d:, :]**2),
                           jnp.vstack([2*(w[:d, :] - xT), 2*w[d:, :]]),
                           jnp.zeros_like(alp)),
        extra_cfg)

    print(jnp.sum(aret[-1]*dalp))

    # problem: v has two parts, v_x and v_b of same size
    # f
    agen, key = grand(key, (6, n))
    # agen *= 2

    ret = cll_ode.integrate(
        jnp.concatenate([t_final/(t_final-t0)*agen[:d, :],
                         -1/(t_final-t0)*agen[:d, :],
                         agen[d:, :]], axis=0),
        None,
        lambda t, w, al: (0*jnp.sum(w), \
                          jnp.zeros_like(w), \
                          jnp.zeros_like(alp)),
        extra_cfg)

    print(cz(cll_ode.man.base.constraint(ret[0][:3, :])))
    xT = ret[0][:3, :] + 2.
    
    aa, key = grand(key, (6, n))
    da, key = grand(key, (6, n))
    
    # @jax.jit

    def euclidean_dist_cost_only(a):
        # alpha is supplied through
        # ab*(t_f - t)/(t_f - t0)
        
        d = a.shape[0] // 2
        a0, a1, ax = t_final/(t_final-t0)*a[:d, :], -1/(t_final-t0)*a[:d, :], a[d:, :]

        @jax.jit
        def fun(t, w, al):
            return jnp.sum((w[:d, :] - xT)**2 + w[d:, :]**2), \
                jnp.vstack([2*(w[:d, :] - xT), 2*w[d:, :]]), \
                jnp.zeros_like(alp)
        
        ret = cll_ode.integrate(
            jnp.concatenate([a0, a1, ax], axis=0),
            None,
            fun,
            extra_cfg)
        return ret[-1]
    
    def euclidean_dist_cost(a):
        # alpha is supplied through
        # ab*(t_f - t)/(t_f - t0)
        
        d = a.shape[0] // 2
        a0, a1, ax = t_final/(t_final-t0)*a[:d, :], -1/(t_final-t0)*a[:d, :], a[d:, :]

        @jax.jit
        def fun(t, w, al):
            return jnp.sum((w[:d, :] - xT)**2 + w[d:, :]**2), \
                jnp.vstack([2*(w[:d, :] - xT), 2*w[d:, :]]), \
                jnp.zeros_like(alp)
        
        ret = cll_ode.adjoint_gradient(
            jnp.concatenate([a0, a1, ax], axis=0),
            None,
            fun,
            extra_cfg)
        return ret[4], jnp.concatenate([
            t_final/(t_final-t0)*ret[9][:d, :] - 1/(t_final-t0)*ret[9][d:2*d, :],
            ret[9][2*d:, :]], axis=0)

    ret0 = euclidean_dist_cost(aa)
    ret1 = euclidean_dist_cost(aa+dlt*da)
    print((ret1[0]-ret0[0])/dlt)
    print(jax.jvp(lambda a: euclidean_dist_cost(a)[0], (aa,), (da,))[1])
    print(jnp.sum(ret0[1]*da))

    # def hyperj(omg, hyper_param):
    optimizer = optax.adam(learning_rate=0.5)

    atan = cll_ode.man.base.aff_proj(cll_ode.x_0_base, xT - cll_ode.x_0_base) - cll_ode.v_0_base
    ab = - cll_ode.v_0_base/(t_final-t0)
    aa = jnp.vstack([ab, atan])
    opt_state = optimizer.init(aa)

    # 4. Create a value-and-gradient function using JAX
    # grad_fn = jax.value_and_grad(euclidean_dist_cost)

    @jax.jit
    def proj_ax(aa):
        d = aa.shape[0]//2
        return jnp.vstack([aa[:d, :], cll_ode.man.base.aff_proj(cll_ode.x_0_base, aa[d:, :])])

    params = proj_ax(aa)
    params_save = params[...]
    metrics_history = {'loss': [], 'grad_norm': []}
    # 5. Run the training loop
    for step in range(500):
        # Compute loss value and gradients simultaneously
        loss_val, grads = euclidean_dist_cost(params)
        metrics_history['loss'].append(loss_val)
        metrics_history['grad_norm'].append(optax.global_norm(grads))
        # Update optimizer state and get parameter updates
        if not jnp.any(jnp.isnan(grads)):
            updates, opt_state = optimizer.update(grads, opt_state, params)
            params_save = params[...]
            params = optax.apply_updates(params, updates)
            
            params = proj_ax(params)
        else:
            break
        
        #params = optax.apply_updates(params, updates)
        #params = proj_ax(params)
        
        if step % 20 == 0:
            print(f"Step {step}: loss = {loss_val:.4f} grads = {optax.global_norm(grads):.4f}")

        if loss_val < 1e-4:
            break

    # print("Trained params:", params)
    print(f"Step {step}: loss = {loss_val:.4f}")

    # smaller step
    
    optimizer = optax.adam(learning_rate=0.1)
    opt_state = optimizer.init(proj_ax(params))

    # 5. Run the training loop
    for step in range(400):
        # Compute loss value and gradients simultaneously
        loss_val, grads = euclidean_dist_cost(params)

        # Update optimizer state and get parameter updates
        updates, opt_state = optimizer.update(grads, opt_state, params)

        # Apply updates to get new parameters
        if not jnp.any(jnp.isnan(updates)):
            params = optax.apply_updates(params, updates)
            params = proj_ax(params)
        else:
            break
        if step % 20 == 0:
            print(f"Step {step}: loss = {loss_val:.4f}")
    
    # print("Trained params:", params)
    print(f"Step {step}: loss = {loss_val:.4f}")

