"""JAX helpers for matrix algebra, tensor operations, and random sampling."""
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import random, jit, lax, custom_jvp


def pos(x):
    """Return the elementwise positive part of a real scalar or array."""
    return 0.5*(x+jnp.abs(x))


def asym(mat):
    """Return the skew-symmetric part ``(mat - mat.T) / 2`` of a square matrix."""
    return 0.5*(mat - mat.T)


def sym2(mat):
    """Return ``mat + mat.T`` for a square matrix."""
    return mat + mat.T


def sym(a):
    """Return the symmetric part ``(a + a.T) / 2`` of a square matrix."""
    return 0.5*sym2(a)


def grand(key, dims):
    """Draw standard normals of shape ``dims`` and return ``(samples, next_key)``."""
    key, sk = random.split(key)
    return random.normal(sk, dims), key


def lyapunov(a, b):
    """Solve ``a @ u + u @ a = b`` for real symmetric matrices.

    The eigenvalues of ``a`` must have nonzero pairwise sums. In particular,
    the system has a unique symmetric solution when ``a`` is positive definite.
    """
    yei, yv = jla.eigh(a)
    return yv@((yv.T@b@yv)/(yei[:, None] + yei[None, :]))@yv.T


def vcat(x, y):
    """Concatenate arrays along their first axis with matching trailing shapes."""
    return jnp.concatenate([x, y], axis=0)


def sinc(x):
    """Return the unnormalized sinc ``sin(x) / x`` of a real scalar.

    A small-argument branch returns the limiting value 1 near zero. Call
    with a concrete scalar because the branch uses a Python conditional.
    """
    if jnp.abs(x) <= 1e-20:
        return 1
    return jnp.sin(x)/x


def sinc1(x):
    """Evaluate ``dsinc(x) / x`` for a concrete real scalar.

    A series near zero gives the limit ``-1/3``.
    """
    if jnp.abs(x) < 1e-6:
        return -1/3 + x*x/2/3/5
    return (x*jnp.cos(x)-jnp.sin(x))/x/x/x


def sinc2(x):
    """Evaluate the derivative of ``sinc1`` divided by ``x`` for a real scalar.

    This uses a Python branch and a series with limit ``1/15`` near zero.
    """
    if jnp.abs(x) < 1e-3:
        return 1/15 - x*x/210 + x*x*x*x / 7560
    return -((x*x-3)*jnp.sin(x) + 3*x*jnp.cos(x))/x**5


def dsinc(x):
    """Evaluate the derivative of the unnormalized sinc for a concrete real scalar."""
    if jnp.abs(x) < 1e-6:
        return -1/3*x + x*x*x/30
    return (x*jnp.cos(x)-jnp.sin(x))/x/x


def dsinc1(x):
    """Evaluate the derivative ``x * sinc2(x)`` for a concrete real scalar."""
    return x*sinc2(x)


def complement_basis_for_vector(xraw):
    """Return an orthonormal basis for the complement of a nonzero real vector.

    For ``xraw`` of length ``n``, the output has shape ``(n, n-1)`` and
    its columns are orthogonal to ``xraw``.
    """
    x = xraw/jnp.sqrt(jnp.sum(xraw*xraw))
    q = 2.*(x[0] > 0) - 1
    p = x[0]/q

    return jnp.concatenate(
        [-q*x[1:].reshape(1, -1),
         jnp.eye(x.shape[0]-1)-1/(1+p)*x[1:][:, None]@x[1:][None, :]])


def esqrtm(x):
    """Return the symmetric square root of a real positive semidefinite matrix.

    The calculation uses the eigenvalues directly and requires them to
    be nonnegative at working precision.
    """
    ei, ev = jla.eigh(x)
    return ev@(jnp.sqrt(ei)[:, None]*ev.T)


def make_complement_basis(x):
    """Complete a real orthonormal frame to an orthogonal basis.

    ``x`` has shape ``(n, p)`` and must have an invertible first ``p``-row
    block. The output has shape ``(n, n-p)`` and spans its orthogonal complement.
    """
    n, p = x.shape
    P = esqrtm(x[:p, :].T@x[:p, :])
    Q = jla.solve(P, x[:p, :].T).T
    return jnp.concatenate([- Q@x[p:, :].T,
                            jnp.eye(n-p) - x[p:, :]@jla.solve(P + jnp.eye(p), x[p:, :].T)],
                           axis=0)


def generate_symmetric_tensor(key, k, m):
    """Draw a fully symmetric tensor with ``m`` axes of length ``k``.

    Each group of indices related by permutations shares one standard-normal
    draw. Return ``(tensor, next_key)``. Both sizes must be positive integers.
    The Python traversal uses concrete array values and runs in eager mode.
    """
    mat = jnp.full(tuple(m*[k]), jnp.nan)
    current_idx = m*[0]
    active_i = m - 1
    tval, key = grand(key, (1,))
    mat = mat.at[tuple(current_idx)].set(tval[0])
    while True:
        if current_idx[active_i] < k - 1:
            current_idx[active_i] += 1
            if jnp.isnan(mat[tuple(current_idx)]):
                i_s = tuple(sorted(current_idx))
                if jnp.isnan(mat[i_s]):
                    tval, key = grand(key, (1,))
                    mat = mat.at[i_s].set(tval[0])
                    # print('Doing %s' % str(i_s))
                mat = mat.at[tuple(current_idx)].set(mat[i_s])
                # print('Doing %s' % str(current_idx))
        elif active_i == 0:
            break
        else:
            next_pos = jnp.where(jnp.array(current_idx)[:active_i] < k-1)[0]
            if next_pos.shape[0] == 0:
                break
            current_idx[next_pos[-1]] += 1
            for jx in range(next_pos[-1]+1, m):
                current_idx[jx] = 0

            active_i = m - 1
            if jnp.isnan(mat[tuple(current_idx)]):
                i_s = tuple(sorted(current_idx))
                if jnp.isnan(mat[i_s]):
                    tval, key = grand(key, (1,))
                    mat = mat.at[i_s].set(tval)
                    # print('Doing %s' % str(i_s))
                mat = mat.at[tuple(current_idx)].set(mat[i_s])
                # print('Doing %s' % str(current_idx))
    return mat, key


def _fill_symmetric(p_raw, k):
    """Fill a k by k matrix with p_raw symmetrically
    """
    p = jnp.zeros((k, k))
    start = 0
    for i in range(k-1):
        p = p.at[i, i+1:].set(p_raw[start:start+k-i-1])
        p = p.at[i+1:, i].set(p_raw[start:start+k-i-1])
        start += k-i-1
    return jnp.fill_diagonal(p, p_raw[-k:], inplace=False)


def tv_mode_product(tensor, x, modes):
    """Contract the final ``modes`` axes of ``tensor`` with the same vector ``x``.

    Each contracted axis must have length ``len(x)``. The remaining tensor
    axes retain their original order.
    """
    v = tensor
    for _ in range(modes):
        v = jnp.tensordot(v, x, axes=1)
    return v


def _gen_so_inertia_matrix(key, n):
    """ generate an n times n symmetric matrix
    with diagonal 1
    """
    i_mat, key = grand(key, (n , n))
    i_mat = sym(jnp.abs(i_mat))
    i_mat = i_mat.at[jnp.diag_indices(n)].set(1.)
    return i_mat, key


def _old_rand_positive_definite(key, n):
    """ generate a positive definite matrix of size n
    """
    # n2 = (n*(n-1)) // 2
    mat, key = grand(key, (n, n))
    mat = mat@mat.T
    return sym(mat), key


def rand_positive_definite(key, n, bounds=None):
    """Draw an ``n`` by ``n`` symmetric matrix and return ``(matrix, next_key)``.

    By default the matrix is a Gaussian Gram matrix. With positive, ordered
    ``bounds=(low, high)``, draw the eigenvalues uniformly in that range and
    use an orthogonal factor from a Gaussian QR decomposition.
    """
    # n2 = (n*(n-1)) // 2
    mat, key = grand(key, (n, n))
    if not bounds:
        return sym(mat@mat.T), key
    mat, _ = jla.qr(mat)
    key, sk = random.split(key)
    ei = random.uniform(sk, (n,), minval =bounds[0], maxval=bounds[1])
    mat = mat@(ei[:, None]*mat.T)
    return sym(mat), key


def _so_metric_opt(lu_mat, a):
    """ bilinear form given by lu_mat operates on a.
    lu_mat is a (n(n-1)/2)*(n(n-1)/2) matrix, operates on vectorization
    of the upper and lower triangular matrices so the overall operation is
    self-adjoint.
    """
    p = a.shape[0]
    rows, cols = jnp.triu_indices(p, 1)

    ret = jnp.empty((p, p))
    ret = ret.at[rows, cols].set(lu_mat@a.take(rows*p+cols))
    ret = ret.at[cols, rows].set(lu_mat@a.T.take(rows*p+cols))
    ret = ret.at[jnp.diag_indices(p)].set(a[jnp.diag_indices(p)])

    return ret


def _inv_so_metric_opt(lu_mat, a):
    """ invert of lu_mat
    """
    p = a.shape[0]
    rows, cols = jnp.triu_indices(p, 1)

    ret = jnp.empty((p, p))
    ret = ret.at[rows, cols].set(jla.solve(lu_mat, a.take(rows*p+cols)))
    # rows, cols = jnp.tril_indices(p, -1)
    ret = ret.at[cols, rows].set(jla.solve(lu_mat, a.T.take(rows*p+cols)))
    ret = ret.at[jnp.diag_indices(p)].set(a[jnp.diag_indices(p)])

    return ret


def unvec_skew(v):
    """Decode a real vector of length ``n*(n-1)//2`` into a skew matrix.

    Entries are in row-major strict upper-triangle order. The decoded upper
    entries are ``-v / sqrt(2)`` and the lower entries have the opposite sign.
    """
    sqrt2 = jnp.sqrt(2.)
    rows = .5 * (1 + jnp.sqrt(1 + 8 * v.shape[0]))
    rows = jnp.round(rows).astype(int)
    result = jnp.zeros((rows, rows))
    result = result.at[jnp.triu_indices(rows, 1)].set(v)

    return (result.T - result)/sqrt2


def unvec_anti_hermitian(v):
    """Decode strict upper-triangle coordinates into a zero-diagonal skew matrix.

    The decoder uses the conjugate transpose and a ``1 / sqrt(2)`` scale.
    Its storage is real, so use real inputs of length ``n*(n-1)//2``.
    """
    sqrt2 = jnp.sqrt(2)
    rows = .5 * (1 + jnp.sqrt(1 + 8 * len(v)))
    rows = int(jnp.round(rows))
    result = jnp.zeros((rows, rows))
    result = result.at[jnp.triu_indices(rows, 1)].set(v)
    return (result.T.conjugate() - result)/sqrt2


def unvech(v):
    """Decode a real vector of length ``n*(n+1)//2`` into a symmetric matrix.

    Supply the upper triangle in row-major order including the diagonal.
    Diagonal coordinates are copied and the strict upper coordinates are
    divided by ``sqrt(2)`` and mirrored. This preserves the Frobenius norm.
    """
    sqrt2 = jnp.sqrt(2)
    # quadratic formula, correct fp error
    rows = .5 * (-1 + jnp.sqrt(1 + 8 * v.shape[0]))
    rows = jnp.round(rows).astype(int)

    result = jnp.zeros((rows, rows))
    result = result.at[jnp.triu_indices(rows)].set(v/jnp.sqrt(2))
    result = result.at[jnp.diag_indices(rows)].set(
        result[jnp.diag_indices(rows)]/sqrt2)
    # result = (result + result.T)/sqrt2
    # divide diagonal elements by 2

    return result + result.T



def lie(a, b):
    """Return the matrix commutator ``a @ b - b @ a``."""
    return a@b - b@a


@custom_jvp
def jpolar(x):
    """Return the orthonormal polar factor of a real full-column-rank matrix.

    The result has the same shape as ``x`` and equals
    ``x @ inv(sqrt(x.T @ x))``. A custom JVP handles repeated positive
    singular values.
    """
    return jla.solve(esqrtm(x.T@x), x.T).T


@jpolar.defjvp
def jpolar_jvp(primals, tangents):
    """Return the polar factor and its directional derivative for one input.

    Pass singleton tuples ``(x,)`` and ``(dx,)``. This is the JVP rule used by
    ``jpolar``.
    """
    (q,), (dq,) = primals, tangents
    ei, ev = jla.eigh(q.T@q)
    vsig = jnp.sqrt(ei)
    # sig = ev@(vsig[:, None]*ev.T)
    isig = ev@((1/vsig)[:, None]*ev.T)
    # print(q@sig)
    m = ev.T@(q.T@dq + dq.T@q)@ev
    # Nested differentiation should use the custom rule for the primal value.
    return jpolar(q), dq@isig \
        - q@ev@((1/vsig)[:, None]*(m/(vsig[:, None] + vsig[None, :]))*(1/vsig)[None, :])@ev.T


@jit
def jdpolar(q, dq):
    """Apply the differential of the orthonormal polar factor at ``q`` to ``dq``.

    The real matrix ``q`` must have full column rank. ``dq`` and the returned
    tangent have the same shape as ``q``.
    """
    ei, ev = jla.eigh(q.T@q)
    vsig = jnp.sqrt(ei)
    # sig = ev@(vsig[:, None]*ev.T)
    isig = ev@((1/vsig)[:, None]*ev.T)
    # print(q@sig)
    m = ev.T@(q.T@dq + dq.T@q)@ev
    dsig = ev@(m/(vsig[:, None] + vsig[None, :]))@ev.T
    return dq@isig - q@isig@dsig@isig


@jit
def tdot(a, b):
    """Multiply corresponding slices of ``(n, p, N)`` and ``(p, q, N)`` arrays.

    The result has shape ``(n, q, N)``.
    """
    return jnp.einsum('ijk,jlk->ilk', a, b)


@jit
def tTdot(a, b):
    """Multiply each slice of ``a`` transposed by the matching slice of ``b``.

    Inputs of shape ``(n, p, N)`` and ``(n, q, N)`` yield ``(p, q, N)``.
    """
    return jnp.einsum('ijk,ilk->jlk', a, b)


@jit
def ttrans(a):
    """Transpose the first two axes of a three-dimensional array."""
    return jnp.einsum('ijk->jik', a)


@jit
def tsym(a):
    """Return the symmetric part of each square matrix on the last axis."""
    return 0.5*(a + jnp.einsum('ijk->jik', a))


@jit
def tasym(a):
    """Return the skew-symmetric part of each square matrix on the last axis."""
    return 0.5*(a - jnp.einsum('ijk->jik', a))


@jit
def cyclic_solve(diag_off, rhs):
    """Solve a symmetric cyclic tridiagonal system for one right-hand side.

    ``diag_off`` has shape ``(n, 2)``. Its first column is the diagonal.
    The second column holds the successive off-diagonal entries, with the
    cyclic corner coefficient in the last row. ``rhs`` has shape ``(n,)``.

    Return the solution of shape ``(n,)`` in the promoted input dtype. The
    Sherman–Morrison construction requires a nonzero leading diagonal entry
    and a nonsingular modified tridiagonal system.
    """
    dtype = jnp.result_type(diag_off, rhs)
    diag_off = diag_off.astype(dtype)
    rhs = rhs.astype(dtype)
    n = diag_off.shape[0]
    c = diag_off[-1, 1]

    # Sherman-Morrison parameter
    gamma = -diag_off[0, 0]

    # Diagonal of ordinary tridiagonal T
    tdiag = diag_off[:, 0].at[0].add(-gamma)
    tdiag = tdiag.at[-1].add(-c * c / gamma)

    # Lower and upper diagonals of T
    zeros = jnp.zeros(n, dtype=dtype)
    dl = zeros.at[1:].set(diag_off[:-1, 1])
    du = zeros.at[:-1].set(diag_off[:-1, 1])

    # u = gamma*e0 + c*e_{n-1}
    u = zeros.at[0].set(gamma).at[-1].set(c)

    # v = e0 + (c/gamma)*e_{n-1}
    v = zeros.at[0].set(1.0).at[-1].set(c / gamma)

    # Solve T y = rhs
    #       T z = u
    # simultaneously.
    # B = jnp.stack((rhs, u), axis=1)

    Y = lax.linalg.tridiagonal_solve(
        dl,
        tdiag,
        du,
        jnp.stack((rhs, u), axis=1),
    )

    y = Y[:, 0]
    z = Y[:, 1]

    # Sherman-Morrison correction
    return y - z * v.dot(y) / (1.0 + v.dot(z))


@jit
def expmv_antisymmetric_thin(U, s, Vh, t, X):
    """Apply the exponential of a skew block operator to the columns of ``X``.

    Supply a real thin SVD ``A = U @ diag(s) @ Vh`` for an ``(n-p, p)``
    matrix. The operator has diagonal blocks zero, the upper-right block
    ``-A.T``, and the lower-left block ``A``. For an ``(n, k)`` matrix
    ``X``, return ``exp(t * operator) @ X`` without forming that exponential.
    """
    # np = Vh.shape[1]   # 50
    p = Vh.shape[1]
    Vha = Vh @ X[:p, :]
    Uhb = U.T @ X[p:, :]

    cs = jnp.cos(t*s)
    ss = jnp.sin(t*s)

    return jnp.concatenate([X[:p, :] - Vh.T@Vha + Vh.T@(cs[:, None]*Vha - ss[:, None]*Uhb),
                            X[p:, :] - U@Uhb + U@(ss[:, None]*Vha + cs[:, None]*Uhb)])
