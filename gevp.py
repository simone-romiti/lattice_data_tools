## generalized eigenvalue problem

import numpy as np
import scipy
import scipy.optimize
import typing
import itertools
# import matplotlib.pyplot as plt



sorting_options = ["lambda", "dot_product", "det", "det_simple"]
# NOTE: keep this explicit instead of `Literal[*sorting_options]`: the star
# subscript syntax is only valid on Python >= 3.11, while this package
# supports Python >= 3.9 (see pyproject.toml).
SortingOption = typing.Literal["lambda", "dot_product", "det", "det_simple"]

def get_sorted_idx(lam, v, v_sort, sorting):
    """
    Sorting the GEVP eigenvalues and eigenvectors using the results at some reference time where the eigenvectors are v_sort
    See Sec. III.A of https://arxiv.org/pdf/2004.10472 and Sec. 3 of https://link.springer.com/article/10.1140/epja/s10050-020-00205-w (same paper. The published version has more details)

    lam: numpy.array of shape (N,). The values are the GEVP eigenvalues lambda_i(t)
    v: numpy.array of shape (N,N). The columns are the eigenvectors v_i(t)
    v_sort: numpy.array of shape (N,N). The columns are the eigenvectors v_i(t0)

    """
    N = lam.shape[0]
    # checking the shapes of the input
    assert(len(lam.shape) == 1)
    assert(v.shape == (N,N) and v_sort.shape == (N,N))
    # finding the orderding based on the criterion
    if sorting == "lambda":
        # ascending mass (state 0 = lightest). Since lambda = exp(-E (t-t0)) and
        # the analysis uses t > t0, this is lambda DESCENDING.
        return np.argsort(-lam)
    #---
    elif sorting == "dot_product":
        c_kl = np.dot(v_sort.T, v) # matrix of v_k(t0) * v_l(t)
        # A rowwise argmax is NOT guaranteed to be a permutation (the same
        # state can be picked twice when two overlaps are close).  Solve the
        # assignment problem instead: maximise sum_k |c_{k,eps(k)}| over
        # permutations eps.
        rows, cols = scipy.optimize.linear_sum_assignment(-np.abs(c_kl))
        return cols[np.argsort(rows)]
    #---
    elif sorting == "det":
        eps_list = list(itertools.permutations(range(N))) # all permutations of the indices from 0 to (N-1)
        c_eps_list = [] # cf. Eq. 31 of https://link.springer.com/article/10.1140/epja/s10050-020-00205-w
        for eps in eps_list:
            c_eps = 1
            for k in range(N):
                # Build the matrix with column k replaced by v[:,k]; do NOT mutate
                # a shared array (the previous in-place restore used the
                # unpermuted reference columns and corrupted the score).
                V_eps = v_sort[:, eps].copy()
                V_eps[:, k] = v[:, k]
                c_eps *= np.linalg.det(V_eps)
            #---
            c_eps_list.append(c_eps)
        #---
        # Choose the permutation maximising |prod det| (Eq. 31 of the reference);
        # return the permutation itself, not the ranking of the scores.
        return np.array(eps_list[np.argmax(np.abs(c_eps_list))])
    #---
    elif sorting == "det_simple":
        eps_list = list(itertools.permutations(range(N))) # all permutations of the indices from 0 to (N-1)
        c_eps_list = [np.abs(np.diagonal(np.dot(v_sort.T, v[:,eps])).prod(axis=0)) for eps in eps_list] # cf. Eq. 32 of https://link.springer.com/article/10.1140/epja/s10050-020-00205-w
        idx_eps_max = np.argmax(c_eps_list)
        return np.array(eps_list[idx_eps_max]) # returning the permutation that gives the maximal c_\\epsilon
    #---
    else:
        raise ValueError(f"Illegal GEVP sorting method: {sorting}")
    #---
#---

def reference_eigenvectors(C: np.ndarray, t0=0, t_sort=1):
    """Reference eigenvectors for the GEVP ordering.

    Computed from the correlator `C` (typically the unbiased-mean correlator)
    at the reference time `t_sort`, using `C(t0)` as the metric, and ordered by
    descending lambda (ascending energy). Pass the result to
    `gevp(..., v_sort=...)` to hold the reference fixed across bootstrap
    samples, while `C(t0)` remains the per-sample metric.
    """
    C0 = np.matrix(C[t0, :, :])
    if np.min(np.linalg.eigvalsh(np.asarray(C0))) <= 0.0:
        C0 = np.matrix(-np.asarray(C0))
    lam_sort, v_sort = scipy.linalg.eigh(a=np.matrix(C[t_sort, :, :]), b=C0)
    idx_ref = np.argsort(-lam_sort)
    return v_sort[:, idx_ref]


def gevp(C: np.ndarray, t0 = 0, sorting: SortingOption = "lambda", t_sort=1, v_sort=None):
    """
    Returns eigenvalues and eigenvectors of the GEVP (Generalized EigenValue Problem): eq. 2.2 of https://arxiv.org/pdf/0902.1265

    The states are ordered by **ascending mass** at the reference time
    `t_sort` (state 0 = lightest = eta, state 1 = eta', ...). **The reference
    slice itself is always ordered by `lambda` (descending)** before it is used
    as the reference for the other times; the `sorting` criterion is applied
    only to the other slices. Since
    $\\lambda_n(t) = e^{-E_n (t-t_0)}$ and the analysis uses $t>t_0$, ascending
    mass corresponds to $\\lambda$ **descending**. The `sorting` criterion then
    tracks these reference states across all time slices:
      - "lambda"      : resort by lambda at every t (descending);
      - "dot_product" : maximise the overlap with the reference eigenvectors;
      - "det"/"det_simple": determinant-based matching.
    Different criteria can therefore give different assignments (and hence
    different effective-mass curves/errors).

    The reference eigenvectors can be fixed externally with `v_sort` (e.g.
    computed once from the unbiased-mean correlator with
    `reference_eigenvectors`). In that case all bootstrap samples use the same
    reference for the ordering, while `C(t0)` is still the per-sample metric.

    Input:
      C: numpy.array of shape (T,N,N)
      t0: index of the time $t_0$
      v_sort: optional (N,N) fixed reference eigenvectors (columns ordered by
              ascending energy)
    Output:
      Lam, V:
        Lam = numpy.array of shape (T,N)
        V = numpy.array of shape (T,N,N)
    
    """
    assert C.shape[1] == C.shape[2]
    T_ext, N = C.shape[0], C.shape[1]
    Lam = np.array(np.zeros(shape=(T_ext,N))) # \lambda_i(t)=e^{-E_i * t}
    V = np.array(np.zeros(shape=(T_ext,N,N)))
    C0 = np.matrix(C[t0,:,:])
    # If C(t0) is not positive definite (e.g. the t=0 contact term is negative
    # definite), use -C(t0) as the metric.  The eigenvectors are unchanged and
    # the returned eigenvalues are positive for t > t0 (they equal
    # exp(-E (t-t0)) evaluated with the flipped metric), so "descending
    # lambda = ascending energy" still holds.  Only the metric slice itself
    # returns lambda(t0) = -1 instead of +1; it carries no mass information.
    if np.min(np.linalg.eigvalsh(np.asarray(C0))) <= 0.0:
        C0 = np.matrix(-np.asarray(C0))
    # Reference order = ascending mass (state 0 = eta). If v_sort is given it is
    # used as the fixed reference; otherwise it is computed from C(t_sort).
    if v_sort is None:
        v_sort = reference_eigenvectors(C=C, t0=t0, t_sort=t_sort)
    else:
        v_sort = np.asarray(v_sort, dtype=float)
        if v_sort.shape != (N, N):
            raise ValueError(f"v_sort has shape {v_sort.shape}, expected {(N, N)}")
    # GEVP for all the other times
    for t in range(T_ext):
        Ct = np.matrix(C[t,:,:])
        lam, v = scipy.linalg.eigh(a=Ct, b=C0)
        # normalizing the vectors
        if t == t_sort:
            # The reference slice must be ordered by lambda (descending) before
            # it can be used as the reference for the other times.
            idx_sort = np.argsort(-lam)
        else:
            idx_sort = get_sorted_idx(lam=lam, v=v, v_sort=v_sort, sorting=sorting)
        Lam[t,:] = lam[idx_sort]
        v_sorted = v[:, idx_sort]
        v_norm = v_sorted/np.sqrt(np.sum(v_sorted**2, axis=0))[np.newaxis,:]
        V[t, :, :] = v_norm
    ####
    return Lam, V
####

