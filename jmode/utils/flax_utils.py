"""Flax NNX module arithmetic and pytree utilities."""

import jax
import jax.numpy as jnp
from flax import nnx


def _zeros_like_module(module: nnx.Module) -> nnx.Module:
    """Creates a copy of an NNX module with all variables
    initialized to zero."""
    graphdef, state = nnx.split(module)
    zero_state = jax.tree.map(jnp.zeros_like, state)
    return nnx.merge(graphdef, zero_state)


def flax_zeros_like(alp: nnx.Module) -> nnx.Module:
    """Return a module with the same structure and zero-valued array leaves."""
    return jax.tree.map(jnp.zeros_like, alp)


def flax_update(a, b, h):
    """Update the state of ``a`` in place with ``a + h * b``.

    The two NNX modules must have matching state structures. The function
    returns ``None``.
    """
    nnx.update(a, jax.tree.map(lambda p, g: p+h*g,
                               nnx.state(a), nnx.state(b)))


def flax_add(a, b, h1, h2):
    """Return a module with the graph of ``a`` and state ``h1*a + h2*b``.

    The two modules must have matching state structures. The input modules
    are left intact.
    """
    # ret = flax_zeros_like(a)
    # nnx.update(ret, jax.tree.map(lambda p, g: h1*p+h2*g,
    # nnx.state(a), nnx.state(b)))
    # return ret
    graphdef, state = nnx.split(a)
    state = jax.tree.map(lambda p, g: h1*p+h2*g,
                         nnx.state(a), nnx.state(b))
    return nnx.merge(graphdef, state)


def flax_random_like(alp: nnx.Module, rstream: nnx.Rngs.RngStream):
    """Return a module with sampled arrays in place of its state leaves.

    Pass a sampler callable such as ``rngs.params.normal`` as ``rstream``.
    It is called with the keyword ``shape`` for each array leaf. The
    sampler determines the output dtype.
    """
    graphdef, state = nnx.split(alp)
    state = jax.tree.map(lambda p: rstream(shape=p.shape),
                         nnx.state(alp))
    return nnx.merge(graphdef, state)


def dot_pytree(a, b):
    """Sum elementwise products across corresponding leaves of real pytrees.

    Use trees whose flattened leaf lists have the same order, length, and
    shapes. The calculation pairs leaves in flattening order using ``zip``.
    """
    leaves_a = jax.tree_util.tree_leaves(a)
    leaves_b = jax.tree_util.tree_leaves(b)
    return sum(jnp.sum(la * lb) for la, lb in zip(leaves_a, leaves_b))


def print_pytree(model):
    """Print the path and value of each array leaf in an NNX module's state."""
    graphdef, state = nnx.split(model)

    # 3. Print a clean, flattened view of the pytree
    leaves, treedef = jax.tree.flatten_with_path(state)

    print("--- NNX PyTree Structure ---")
    for key_path, value in leaves:
        print(f"state{jax.tree_util.keystr(key_path)}: {value}")
