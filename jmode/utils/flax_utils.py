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
    """Creates a copy of an NNX module with all variables
    initialized to zero."""
    return jax.tree.map(jnp.zeros_like, alp)


def flax_update(a, b, h):
    """
    """
    nnx.update(a, jax.tree.map(lambda p, g: p+h*g,
                               nnx.state(a), nnx.state(b)))


def flax_add(a, b, h1, h2):
    # ret = flax_zeros_like(a)
    # nnx.update(ret, jax.tree.map(lambda p, g: h1*p+h2*g,
    # nnx.state(a), nnx.state(b)))
    # return ret
    graphdef, state = nnx.split(a)
    state = jax.tree.map(lambda p, g: h1*p+h2*g,
                         nnx.state(a), nnx.state(b))
    return nnx.merge(graphdef, state)


def flax_random_like(alp: nnx.Module, rstream: nnx.Rngs.RngStream):
    graphdef, state = nnx.split(alp)
    state = jax.tree.map(lambda p: rstream(shape=p.shape),
                         nnx.state(alp))
    return nnx.merge(graphdef, state)


def dot_pytree(a, b):
    leaves_a = jax.tree_util.tree_leaves(a)
    leaves_b = jax.tree_util.tree_leaves(b)
    return sum(jnp.sum(la * lb) for la, lb in zip(leaves_a, leaves_b))


def print_pytree(model):
    graphdef, state = nnx.split(model)

    # 3. Print a clean, flattened view of the pytree
    leaves, treedef = jax.tree.flatten_with_path(state)

    print("--- NNX PyTree Structure ---")
    for key_path, value in leaves:
        print(f"state{jax.tree_util.keystr(key_path)}: {value}")
