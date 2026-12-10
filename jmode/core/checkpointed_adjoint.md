# Checkpointing the discrete adjoint

## Nonuniform checkpointing for adjoint integration

The discrete adjoint method needs the forward states in reverse chronological
order. Nonuniform checkpointing saves selected states during forward
integration. To recover a missing state, restart the forward solver from the
checkpoint on its left. Recover the whole interval in one pass, use its states
for the adjoint steps, and reuse the temporary storage for the next interval.

The path payoff can return a vector of quantities at each time node. JMODE
integrates each component, then applies `path_reduce` to the vector of
integrals. The reducer's scalar output is added to the terminal payoff to
form the objective. For example, the ring oscillator objective applies its
weighted positive-part sum after integrating the individual rates.

### Checkpoint schedule

Let $N$ be the number of integration steps and $r$ the length of the last
checkpoint interval in steps. Construct the checkpoint indices backward
from $N$ with spacings

$$
r,\quad r+2,\quad r+3,\quad r+4,\quad\ldots
$$

until reaching zero. The checkpoints are closer together near the end of the
trajectory, with the interval at the beginning shortened as needed to reach
zero. JMODE uses $r=1$, so the two nodes needed for the first adjoint step
are already saved. For $N=30$, the schedule is

```text
Checkpoint index      0    4   11   17   22   26   29   30
Interval length         4    7    6    5    4    3    1
```

### Algorithm

1. **Integrate forward** and save the scheduled checkpoints, including the
   initial and terminal states.
2. **Initialize the adjoint** from the terminal payoff derivative evaluated
   at the saved terminal state.
3. **Process the intervals in reverse order.** Within each interval, use
   forward integration to recover the missing states, then take the
   corresponding adjoint steps from right to left. The reconstructed states
   can be overwritten once that interval is complete.

### Computational complexity

For fixed $r$ and a nonempty trajectory, this schedule has the following
properties.

- Peak storage for trajectory states scales as $O(\sqrt{N})$. Full-trajectory
  storage scales as $O(N)$.
- Each missing forward state is reconstructed once.
- The original integration and replay together take fewer than $2N$
  forward steps.
- The schedule works with one-step integrators and discrete adjoints that
  can restart and evaluate a step using the saved node data.

The schedule uses a single level of checkpoints and one reusable interval
buffer.

## Implementation in JMODE

Each reverse step of the discrete adjoint needs the forward states at both ends
of that step and the constraint multiplier at the right endpoint.
`ParametrizedODE.adjoint_gradient` saves selected state–multiplier pairs during
forward integration. During the reverse sweep, it reconstructs the interior of
one checkpoint interval at a time. Both storage modes use the same
`_adjoint_step` on the recovered or stored pairs. The unconstrained variant
shares this algorithm and uses an empty multiplier array.
[Adjoint implementation](./parametrized_ode.py) · [Unconstrained implementation](./unconstrained_parametrized_ode.py)

### Using the two storage modes

For an ODE and its payoff callbacks, pass the same parameters, time grid,
iteration limit, and quadrature rule to both calls.

```python
args = (alp, path_payoff, terminal_payoff, ts, n_inner, quadrature)
checkpointed = ode.adjoint_gradient(*args)  # store_trajectory=False
full_history = ode.adjoint_gradient(*args, store_trajectory=True)

objective = checkpointed[4]
gradient = checkpointed[-1]
```

Both calls return the same result layout. Element `[3]` is the unreduced path
integral. Set `path_reduce=...` in both calls if the objective applies a scalar
function to that integral. For a forward-only calculation, `integrate` with its
default `store_trajectory=False` streams through the grid without building the
checkpoints used by the adjoint.

### What a checkpoint contains

Let the grid have nodes $t_0,\ldots,t_N$, states $y_0,\ldots,y_N$, and
$h_i=t_i-t_{i-1}$. The multiplier $\mu_i$ belongs to the step arriving at
$y_i$. In the constrained solver, the step equations are

$$
F_i(y_i,\mu_i;y_{i-1},\alpha) =
\begin{pmatrix}
y_i-\operatorname{n\_func}(y_i,\mu_i)-y_{i-1}
-h_i K(t_{i-1},h_i,y_{i-1},y_i,\alpha)\\
C(y_i)
\end{pmatrix}=0 .
$$

Here $K$ is the ambient integrator contribution and $C$ is the manifold
constraint. The forward iteration starts with $y_{i-1}$ as the endpoint
guess and $\mu_{i-1}$ as the multiplier guess. Thus the saved pair
$(y_i,\mu_i)$ supplies both the data for the adjoint of step $i$ and the
initial guesses needed to replay step $i+1$. At node zero the pair is
$(x_0(\alpha),\texttt{initialize\_mu}())$.

### Forward integration

The adjoint calls `checkpoint_grid(N, 1)` to choose the indices
$0=c_0<c_1<\cdots<c_M=N$ for $M$ intervals. With $N=0$, the checkpoint
list contains only node zero and the sweep has no steps.

1. Compute the initial state and multiplier. Run all $N$ forward steps in
   time order using the selected ambient integrator and the configured
   `n_inner`. Check the forward step and constraint residuals at each node.
2. Save the pair $(y_i,\mu_i)$ at each checkpoint. Internally,
   `_forward_checkpoints` uses a `lax.scan` over interval endpoints and a
   `lax.fori_loop` over the steps inside each interval. Its saved outputs
   are two stacked arrays, one for states and one for multipliers.
3. Keep the terminal state for the terminal payoff. If `path_reduce` is
   supplied, accumulate the unreduced path integral during this pass.
   That integral supplies the reducer's derivative before the sweep starts.

### Replay and reverse sweep

Initialize the adjoint from the derivative of the terminal payoff. Handle the
last interval first. It is exactly one step, so both of its endpoint states
and its right multiplier come directly from the checkpoint arrays.

For every earlier interval $[s,e]=[c_j,c_{j+1}]$, processed from right to left,
`_adjoint_checkpoints` does the following.

1. Place the two saved endpoint pairs in slots $0$ and $e-s$ of the work
   buffer. Its capacity is one more than the largest interval length.
2. Starting from the pair at $s$, call the same `_advance` routine at
   nodes $s+1,\ldots,e-1$, storing each recovered pair in the buffer.
   Use the same parameter, times from `ts`, and `n_inner` as on the original
   forward pass. The original pass already checked acceptance of these steps.
3. Sweep from $i=e$ down to $i=s+1$. Pass $(y_{i-1},y_i,\mu_i)$ and the
   incoming adjoint to `_adjoint_step`. Carry the adjoint at $s$ and the
   running gradient sums into the interval on the left. Reuse the buffers
   to hold that interval.

For example, after reversing $29\to30$, replay from node 26 to recover
nodes 27 and 28. The saved pair at node 29 completes the interval, so the
next three reverse steps are $28\leftarrow29$, $27\leftarrow28$, and
$26\leftarrow27$. Each reverse step uses the multiplier at its right end.
The reverse traversal covers each step once, including steps that end at
checkpoints. The initial-node payoff contribution is handled separately
before the final pullback through $x_0(\alpha)$.

#### How the payoffs enter the reverse sweep

Write the objective as $g(t_N,y_N,\alpha)+R(I)$ with
$I=\sum_{i=0}^N w_i f(t_i,y_i,\alpha)$.
The $w_i$ are quadrature weights, while $h_i$ comes from the time grid and
enters the step equations. With the right rule, $w_0=0$ and $w_i=h_i$ for
$i\ge 1$. For the other quadrature rules the weights assume a uniform grid.

- With no `path_reduce`, $R$ is the identity. The path payoff supplies a
  scalar and its derivatives with respect to the state and parameters. In
  checkpoint mode the reverse sweep accumulates the scalar path payoff and
  its weighted derivative contributions.
- With `path_reduce=R`, the path callback supplies the scalar or vector
  integrand alone. Once the forward pass has computed $I$, the reverse
  sweep evaluates $\bar I=\nabla R(I)$ once. The pullback of each node's
  integrand receives the cotangent $w_i\bar I$.

At node $i$, the state contribution from the payoff is added to the incoming
state adjoint. The code solves the transpose of the step equations linearized
in $(y_i,\mu_i)$ with that sum as the state right-hand side and zero as the
multiplier right-hand side. It uses the resulting covectors to propagate the
adjoint to $y_{i-1}$ and accumulate the contribution of the step to the
parameter gradient. The total gradient combines the step contributions, the
explicit parameter derivatives of the terminal and path payoffs, and the
pullback of the initial-state adjoint through $x_0(\alpha)$.

### Storage and runtime

Let $L=\max_j(c_{j+1}-c_j)$ on a nonempty grid. Full storage saves one
state–multiplier pair per time step, plus the initial data. The checkpoint
mode saves $M+1$ pairs and reserves buffer space for $L+1$ pairs when there
is more than one interval. The interval lengths grow linearly as the schedule
is built, so covering $N$ steps takes $O(\sqrt{N})$ intervals and the longest
has $O(\sqrt{N})$ steps. This bound covers trajectory storage. The time grid and
quadrature weights still use $O(N)$ space, and the parameter gradients and
step solver have their own storage costs.

Both modes run $N$ forward steps and $N$ discrete adjoint steps on a
successful grid. Checkpointing adds
$\sum_{j=0}^{M-1}(c_{j+1}-c_j-1)=N-M$ forward advances to fill the
interval interiors. At $N=400{,}000$, the schedule saves 894 pairs and the
buffer holds up to 894 pairs. It replays 399,107 forward advances. These
replay advances omit the forward residual checks. The timing overhead
therefore depends on the cost of the forward iteration, the adjoint
transpose solves, and the payoff, as well as the storage traffic.

Both sweeps use compiled JAX loops. Buffer updates written with `.at[].set()`
carry the same fixed-shape arrays through the loop, giving XLA an
opportunity to reuse their storage. A change in shapes or static JIT
arguments, such as the payoff callback, can trigger compilation. For
mixed-precision inputs, the implementation executes the first reverse step
before entering the loop so that its accumulators can adopt the promoted
dtypes before JAX requires the loop carry types to stay fixed.

### Checking the result

Compare the total objective and gradient from both storage modes with the
same arguments and numerical tolerances. For a directional check, take a
JVP of the objective returned by `integrate(...)[-1]` and compare it with
the inner product of the adjoint gradient and the same direction. Use
floating-point tolerances, especially for the scalar path sum, which can
be accumulated in a different order in the two storage modes.
[Example regression test](../../tests/test_neural_ipca_transport.py)

A failed forward step prevents the reverse sweep. A failed transpose solve
stops the sweep at that step. In ordinary Python calls `adjoint_gradient`
raises the corresponding convergence error. Under JIT the numerical result
is invalidated. Use `adjoint_gradient_with_status` and inspect
`status.forward` and `status.transpose`, or call `status.raise_if_failed()`
after returning from the compiled computation.
