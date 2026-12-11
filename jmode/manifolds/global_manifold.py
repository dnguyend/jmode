"""Base class for manifold in global embedded coordinates
"""
from typing import Any
from abc import ABCMeta, abstractmethod

from jax import (jit, jvp, vjp, linearize, linear_transpose,
                 ShapeDtypeStruct, Array)

import jax.numpy as jnp
from ..utils.random import RandomKey


class GlobalManifold(metaclass=ABCMeta):
    """Constraint and projection operations for an embedded manifold.

    Subclasses provide the ambient state shape, the multiplier shape, and
    the constraint and normal correction for a feasible step. The default
    derivative products use JAX and the ambient inner product is Euclidean.
    """
    @abstractmethod
    def __init__(self) -> None:
        """Constructor

        :param shape: shape of the ambient vector space,
        :param dim: dimension of the manifold.
        """
        self.shape: Any = None
        self.dim: Any = None
        self.coshape: Any = None
        raise NotImplementedError

    def name(self) -> str:
        """ name of the manifold.
        """
        raise NotImplementedError

    def inner_ambient(self, a: Array, b: Array) -> Array:
        """ Inner product of the ambient space

        :param a: a vector in ambient space,
        :param b: a vector in ambient space,
        :return: the inner product of a and b using the metric :math:`\\mathsf{g}` .
        """
        return jnp.sum(a*b)

    @jit(static_argnums=(0,))
    def aff_proj(self, x: Array, omg: Array) -> Array:
        """ an affine projection
        :param x: a point on the manifold,
        :param omg: a vector on the ambient manifold :math:`\\mathcal{E}` ,
        :returns: a point the tangent space at x.

        """
        return omg - self.n_func(x, self.d_constraint(x, omg))

    @jit(static_argnums=(0,))
    def aff_proj_T(self, x: Array, omg: Array) -> Array:
        """ an affine projection
        :param x: a point on the manifold,
        :param omg: a vector on the ambient manifold :math:`\\mathcal{E}` ,
        :returns: a point the tangent space at x.
        """
        return linear_transpose(lambda b: self.aff_proj(x, b), ShapeDtypeStruct.like(x))(omg)[0]

    @jit(static_argnums=0)
    def d_aff_proj(self, x: Array, dx: Array, omg: Array) -> Array:
        """ derivative of projection
        :param x: a point on the manifold,
        :param omg: a vector on the ambient manifold :math:`\\mathcal{E}` ,
        :returns: derivative of aff_proj(x, omg) in direction dx
        """
        return linearize(lambda x: self.aff_proj(x, omg), x)[1](dx)

    def d_aff_proj_T(self, x: Array, dx: Array, omg: Array) -> Array:
        """ derivative of the adjoint projection
        :param x: a point on the manifold,
        :param omg: a vector on the ambient manifold :math:`\\mathcal{E}` ,
        :returns: derivative of aff_proj_T(x, omg) in direction dx

        """
        return jvp(lambda x: self.aff_proj_T(x, omg), (x,), (dx,))[1]

    def x_aff_proj(self, x: Array, pp: Array, omg: Array) -> Array:
        """ adjoint of the directional derivatives.
        :param x: a point on the manifold,
        :param omg: a vector on the ambient manifold :math:`\\mathcal{E}` ,
        :returns: gradient of the map x \\mapsto <aff_proj(x, omg), pp>.
        this is an element of the cotangent bundle.
        """
        return vjp(lambda x: self.aff_proj(x, omg), x)[1](pp)[0]

    def rand_ambient(self, key: RandomKey) -> Array:
        """Random ambient vector.
        """
        return key.randn(self.shape)

    def rand_vec(self, key: RandomKey, x: Array) -> Array:
        """Random tangent vector at x.
        """
        omg = key.randn(self.shape)
        return self.aff_proj(x, omg)

    def rand_point(self, key: RandomKey) -> Array:
        """ A random point on the manifold.
        """
        raise NotImplementedError

    def n_func(self, x: Array, mu: Array) -> Array:
        """Map a constraint-space multiplier to an ambient normal correction."""
        raise NotImplementedError

    @jit(static_argnums=(0,))
    def n_func_adj(self, x: Array, pp: Array) -> Array:
        """ adjoint of mu mapsto self.n_func(y, mu),
        * could be anything of shape mu, since the map is linear in mu
        """
        return linear_transpose(lambda mu: self.n_func(x, mu), ShapeDtypeStruct(self.coshape, x.dtype))(pp)[0]

    def constraint(self, y: Array) -> Array:
        """Return zero at feasible states and residuals in ``coshape``."""
        raise NotImplementedError

    @jit(static_argnums=(0,))
    def d_constraint(self, y: Array, xi: Array) -> Array:
        return linearize(self.constraint, y)[1](xi)

    @jit(static_argnums=(0,))
    def d_constraint_adj(self, y: Array, mu: Array) -> Array:
        """ adjoint of xi mapsto self.d_constraint(y, xi), or
        should be override instead of using that definition
        """
        return vjp(self.constraint, y)[1](mu)[0]

    @jit(static_argnums=(0,))
    def d_n_func(self, y: Array, xi: Array, mu: Array) -> Array:
        """ jax.jvp(lambda y: self.n_func(y, mu), (y,), (xi,))[1]
        """
        return linearize(lambda y: self.n_func(y, mu), y)[1](xi)

    @jit(static_argnums=(0,))
    def x_n_func(self, y: Array, pp: Array, mu: Array) -> Array:
        """ This is needed in the iteration.
        Must implement this to use adjoint_gradient
        jax.grad(lambda y: self.inner_ambient(self.n_func(y), pp))(y)
        """
        # return grad(lambda y: self.inner_ambient(self.n_func(y), pp))(y)
        return vjp(lambda y: self.n_func(y, mu), y)[1](pp)[0]

    @jit(static_argnums=(0,))
    def d_n_func_adj(self, y: Array, xi: Array, pp: Array) -> Array:
        """ adjoint of the map mu mapsto self.d_n_func(y, xi, mu)
        jax.grad(lambda mu: self.inner_ambient(self.d_n_func(y, mu), pp))(.)
        """
        return linearize(lambda y: self.n_func_adj(y, pp), y)[1](xi)

    @jit(static_argnums=(0,))
    def kpp_inv_adj(self, y: Array, mu: Array,
                    dy: Array, dmu: Array) -> tuple[Array, Array]:
        rm = dmu + self.n_func_adj(y, dy)
        ry = dy - self.d_constraint_adj(y, rm)

        return ry, rm

    @jit(static_argnums=(0,))
    def kpp(self, y: Array, mu: Array,
            dy: Array, dmu: Array) -> tuple[Array, Array]:
        return dy - self.n_func(y, dmu), self.d_constraint(y, dy)

    @jit(static_argnums=(0,))
    def kpp_inv(self, y: Array, mu: Array,
                dy: Array, dmu: Array) -> tuple[Array, Array]:
        return dy - self.n_func(y, self.d_constraint(y, dy)) \
            + self.n_func(y, dmu), \
            dmu - self.d_constraint(y, dy)

    @jit(static_argnums=(0))
    def zeros_coshape(self) -> Array:
        return jnp.zeros(self.coshape)

    @jit(static_argnums=(0))
    def approx_nearest(self, z: Array) -> Array:
        """ Only needed if use retractive_euler
        """
        raise NotImplementedError
    
    @jit(static_argnums=(0))
    def d_approx_nearest(self, z: Array, dz: Array) -> tuple[Array, Array]:
        """ Only needed if use retractive_euler
        """
        raise NotImplementedError
