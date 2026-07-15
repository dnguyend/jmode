"""Base class for manifold in global embedded coordinates
"""
from functools import partial
from abc import ABCMeta, abstractmethod

import jax
import jax.numpy as jnp
from ..utils.utils import (grand)


class GlobalManifold(metaclass=ABCMeta):
    """A manifold :math:`\\mathcal{M}` embedded in a vector space :math:`\\mathcal{E}` .
    """
    @abstractmethod
    def __init__(self):
        """Constructor

        :param shape: shape of the ambient vector space,
        :param dim: dimension of the manifold.
        """
        self.shape = None
        self.dim = None
        raise NotImplementedError

    def name(self):
        """ name of the manifold.
        """
        raise NotImplementedError

    def inner_ambient(self, a, b):
        """ Inner product of the ambient space

        :param a: a vector in ambient space,
        :param b: a vector in ambient space,
        :return: the inner product of a and b using the metric :math:`\\mathsf{g}` .
        """
        return jnp.sum(a*b)

    @partial(jax.jit, static_argnums=(0,))
    def aff_proj(self, x, omg):
        """ an affine projection
        :param x: a point on the manifold,
        :param omg: a vector on the ambient manifold :math:`\\mathcal{E}` ,
        :returns: a point the tangent space at x.

        """
        raise NotImplementedError

    @partial(jax.jit, static_argnums=(0,))
    def d_aff_proj(self, x, dx, omg):
        """ derivative of projection
        :param x: a point on the manifold,
        :param omg: a vector on the ambient manifold :math:`\\mathcal{E}` ,
        :returns: derivative of aff_proj(x, omg) in direction dx

        """
        raise NotImplementedError

    @partial(jax.jit, static_argnums=(0,))
    def d_aff_proj_T(self, x, dx, omg):
        """ derivative of the adjoint projection
        :param x: a point on the manifold,
        :param omg: a vector on the ambient manifold :math:`\\mathcal{E}` ,
        :returns: derivative of aff_proj_T(x, omg) in direction dx

        """
        raise NotImplementedError

    def x_aff_proj(self, x, omg, pp):
        """ adjoint of the directional derivatives.
        # 
        :param x: a point on the manifold,
        :param omg: a vector on the ambient manifold :math:`\\mathcal{E}` ,
        :returns: gradient of the map x \mapsto <aff_proj(x, omg), pp>.
        this is an element of the cotangent bundle.
        """
        raise NotImplementedError

    def rand_ambient(self, key):
        """Random ambient vector.
        """
        return grand(key, self.shape)

    def rand_vec(self, key, x):
        """Random tangent vector at x.
        """
        omg, key = grand(key, self.shape)
        return self.aff_proj(x, omg), key

    def rand_point(self, key):
        """ A random point on the manifold.
        """
        raise NotImplementedError

    def n_func(self, y, a):
        raise NotImplementedError

    def n_func_adj(self, y, pp):
        raise NotImplementedError

    def constraint(self, y):        
        raise NotImplementedError

    def d_constraint(self, xi, y):
        raise NotImplementedError

    def d_constraint_adj(self, y, a):
        raise NotImplementedError

    def d_n_func(self, y, a, xi):
        raise NotImplementedError

    def d_n_func_adj(self, y, pp, mu):
        raise NotImplementedError

    @jax.jit(static_argnums=(0,))
    def kpp_inv_adj(self, y, mu, dy, dmu):
        rm = dmu + self.n_func_adj(y, dy)        
        ry =  dy  - self.d_constraint_adj(y, rm)
        
        return ry, rm

    def kpp(self, y, mu, dy, dmu):
        return dy - self.n_func(y, dmu), self.d_constraint(y, dy)

    def kpp_inv(self, y, mu, dy, dmu):
        return dy - self.n_func(y, self.d_constraint(y, dy)) + self.n_func(y, dmu),\
            dmu - self.d_constraint(y, dy) 

