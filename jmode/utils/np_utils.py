"""various utils for the project
"""
import numpy as np
import numpy.linalg as la
from numpy.random import randn, uniform


def pos(x):
    """ max(x, 0), jit friendly
    """
    return 0.5*(x+np.abs(x))


def asym(mat):
    return 0.5*(mat - mat.T)


def sym2(mat):
    return mat + mat.T


def sym(a):
    return 0.5*sym2(a)


def lyapunov(a, b):
    """solve aU + Ua = b
    A, B, U are symmetric
    """
    yei, yv = la.eigh(a)
    return yv@((yv.T@b@yv)/(yei[:, None] + yei[None, :]))@yv.T


def vcat(x, y):
    """vertical concatenate
    """
    return np.concatenate([x, y], axis=0)


def sinc(x):
    """ better sinc than
    """
    if np.abs(x) <= 1e-20:
        return 1
    return np.sin(x)/x


def sinc1(x):
    """sinc1 is dsinc/x
    """
    if np.abs(x) < 1e-6:
        return -1/3 + x*x/2/3/5
    return (x*np.cos(x)-np.sin(x))/x/x/x


def sinc2(x):
    """ helper  function, derivative of sinc1 = x*sinc2(x)
    """
    if np.abs(x) < 1e-3:
        return 1/15 - x*x/210 + x*x*x*x / 7560
    return -((x*x-3)*np.sin(x) + 3*x*np.cos(x))/x**5


def dsinc(x):
    """Derivative of sinc
    """
    if np.abs(x) < 1e-6:
        return -1/3*x + x*x*x/30
    return (x*np.cos(x) - np.sin(x))/x/x


def dsinc1(x):
    """sinc1 is dsinc/x
    dsinc1 is its derivative
    """
    return x*sinc2(x)


def complement_basis_for_vector(xraw):
    """ complement basis of xraw, a non zero vector. Assume  x[0] !=0
    """
    x = xraw/np.sqrt(np.sum(xraw*xraw))
    q = 2.*(x[0] > 0) - 1
    p = x[0]/q

    return np.concatenate(
        [-q*x[1:].reshape(1, -1),
         np.eye(x.shape[0]-1)-1/(1+p)*x[1:][:, None]@x[1:][None, :]])


def esqrtm(x):
    """ sqrtm by eigenvalue
    """
    ei, ev = la.eigh(x)
    return ev@(np.sqrt(ei)[:, None]*ev.T)


def make_complement_basis(x):
    """ make complement basis of     
    """
    n, p = x.shape
    P = esqrtm(x[:p, :].T@x[:p, :])
    Q = la.solve(P, x[:p, :].T).T
    return np.concatenate([- Q@x[p:, :].T,
                           np.eye(n-p) - x[p:, :]@la.solve(P + np.eye(p), x[p:, :].T)],
                          axis=0)


def generate_symmetric_tensor(k, m):
    """Generating symmetric tensor size k,m
    """
    mat = np.full(tuple(m*[k]), np.nan)
    current_idx = m*[0]
    active_i = m - 1
    tval, key = randn((1,))
    mat = mat.at[tuple(current_idx)].set(tval[0])
    while True:
        if current_idx[active_i] < k - 1:
            current_idx[active_i] += 1
            if np.isnan(mat[tuple(current_idx)]):
                i_s = tuple(sorted(current_idx))
                if np.isnan(mat[i_s]):
                    tval, key = randn(key, (1,))
                    mat = mat.at[i_s].set(tval[0])
                    # print('Doing %s' % str(i_s))
                mat = mat.at[tuple(current_idx)].set(mat[i_s])
                # print('Doing %s' % str(current_idx))
        elif active_i == 0:
            break
        else:
            next_pos = np.where(np.array(current_idx)[:active_i] < k-1)[0]
            if next_pos.shape[0] == 0:
                break
            current_idx[next_pos[-1]] += 1
            for jx in range(next_pos[-1]+1, m):
                current_idx[jx] = 0

            active_i = m - 1
            if np.isnan(mat[tuple(current_idx)]):
                i_s = tuple(sorted(current_idx))
                if np.isnan(mat[i_s]):
                    tval, key = randn((1,))
                    mat = mat.at[i_s].set(tval)
                    # print('Doing %s' % str(i_s))
                mat = mat.at[tuple(current_idx)].set(mat[i_s])
                # print('Doing %s' % str(current_idx))
    return mat, key


def _fill_symmetric(p_raw, k):
    """Fill a k by k matrix with p_raw symmetrically
    """
    p = np.zeros((k, k))
    start = 0
    for i in range(k-1):
        p[i, i+1:] = p_raw[start:start+k-i-1]
        p[i+1:, i] = p_raw[start:start+k-i-1]
        start += k-i-1
    return np.fill_diagonal(p, p_raw[-k:], inplace=False)


def tv_mode_product(tensor, x, modes):
    """ Evaluating tensor subsituting x for the last modes times indices
    """
    v = tensor
    for _ in range(modes):
        v = np.tensordot(v, x, axes=1)
    return v


def _gen_so_inertia_matrix(key, n):
    """ generate an n times n symmetric matrix
    with diagonal 1
    """
    i_mat, key = randn((n , n))
    i_mat = sym(np.abs(i_mat))
    i_mat = i_mat.at[np.diag_indices(n)].set(1.)
    return i_mat, key


def rand_positive_definite(n, bounds=None):
    """ generate a positive definite matrix of size n
    """
    # n2 = (n*(n-1)) // 2
    mat, key = randn((n, n))
    if not bounds:
        return sym(mat@mat.T), key
    mat, _ = la.qr(mat)
    ei = uniform(lo=bounds[0], hi=bounds[1], shape=(n,))
    mat = mat@(ei[:, None]*mat.T)
    return sym(mat)


def _so_metric_opt(lu_mat, a):
    """ bilinear form given by lu_mat operates on a.
    lu_mat is a (n(n-1)/2)*(n(n-1)/2) matrix, operates on vectorization
    of the upper and lower triangular matrices so the overall operation is
    self-adjoint.
    """
    p = a.shape[0]
    rows, cols = np.triu_indices(p, 1)

    ret = np.empty((p, p))
    ret = ret.at[rows, cols].set(lu_mat@a.take(rows*p+cols))
    ret = ret.at[cols, rows].set(lu_mat@a.T.take(rows*p+cols))
    ret = ret.at[np.diag_indices(p)].set(a[np.diag_indices(p)])

    return ret


def _inv_so_metric_opt(lu_mat, a):
    """ invert of lu_mat
    """
    p = a.shape[0]
    rows, cols = np.triu_indices(p, 1)

    ret = np.empty((p, p))
    ret = ret.at[rows, cols].set(la.solve(lu_mat, a.take(rows*p+cols)))
    # rows, cols = jnp.tril_indices(p, -1)
    ret = ret.at[cols, rows].set(la.solve(lu_mat, a.T.take(rows*p+cols)))
    ret = ret.at[np.diag_indices(p)].set(a[np.diag_indices(p)])

    return ret


def unvec_skew(v):
    """ unravel a n(n-1)//2 vector to anti hermitian matrix
    """
    sqrt2 = np.sqrt(2.)
    rows = .5 * (1 + np.sqrt(1 + 8 * v.shape[0]))
    rows = np.round(rows).astype(int)
    result = np.zeros((rows, rows))
    result = result.at[np.triu_indices(rows, 1)].set(v)

    return (result.T - result)/sqrt2


def unvec_anti_hermitian(v):
    """ unravel a n(n-1)//2 vector to anti hermitian matrix
    """
    sqrt2 = np.sqrt(2)
    rows = .5 * (1 + np.sqrt(1 + 8 * len(v)))
    rows = int(np.round(rows))
    result = np.zeros((rows, rows))
    result = result.at[np.triu_indices(rows, 1)].set(v)
    return (result.T.conjugate() - result)/sqrt2


def unvech(v):
    """ Unvvectorize a symmetric matrix to a real vector
    Undoing the vech operation.
    sqrt2*upper triangular part concatenate with diagonal
    This is compatible with the trace(a@b) metric

    Parameters
    ----------
    v  : A vector
    Returns
    ----------
    the symmetric matrix undoing the vech operation
    """
    sqrt2 = np.sqrt(2)
    # quadratic formula, correct fp error
    rows = .5 * (-1 + np.sqrt(1 + 8 * v.shape[0]))
    rows = np.round(rows).astype(int)

    result = np.zeros((rows, rows))
    result = result.at[np.triu_indices(rows)].set(v/np.sqrt(2))
    result = result.at[np.diag_indices(rows)].set(
        result[np.diag_indices(rows)]/sqrt2)
    # result = (result + result.T)/sqrt2
    # divide diagonal elements by 2

    return result + result.T


def lie(a, b):
    """ Lie Bracket
    """
    return a@b - b@a


