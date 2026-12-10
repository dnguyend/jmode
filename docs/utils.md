# Utilities API reference

`jmode.utils.utils` contains JAX array operations used by the solvers,
including matrix decompositions, structured solves, and tensor operations.
`jmode.utils.np_utils` contains NumPy counterparts. The Flax helpers work
on NNX module state, and `RandomKey` provides a mutable key for eager setup
and example code.

For the matrix helpers, transpose is the ordinary transpose except for
the explicitly anti-Hermitian operation. The tensor helpers `tdot`,
`tTdot`, `ttrans`, `tsym`, and `tasym` put the slice or batch axis last.

## JAX numerical utilities

```{eval-rst}
.. automodule:: jmode.utils.utils
   :members:
   :undoc-members:
   :exclude-members: jpolar

.. autofunction:: jmode.utils.utils.jpolar(x)
```

## NumPy numerical utilities

```{eval-rst}
.. automodule:: jmode.utils.np_utils
   :members:
   :undoc-members:
```

## Flax NNX and pytree utilities

```{eval-rst}
.. automodule:: jmode.utils.flax_utils
   :members:
   :undoc-members:
   :exclude-members: flax_random_like

.. autofunction:: jmode.utils.flax_utils.flax_random_like(alp, rstream)
```

## Random keys

```{eval-rst}
.. automodule:: jmode.utils.random
   :members:
   :undoc-members:
```
