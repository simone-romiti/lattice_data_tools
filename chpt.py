"""Chiral-perturbation-theory helpers.

Currently this module provides the finite-volume function
``g1_tilde(lambda)`` of Eq. (27) of arXiv:2104.06747,

.. math::

    \\tilde g_1(\\lambda)
    = 4 \\sum_{n=1}^{\\infty} \\frac{m(n)}{\\sqrt n\\,\\lambda}
      K_1(\\sqrt n\\,\\lambda),

where :math:`m(n)` is the number of integer vectors
:math:`\\vec n=(n_1,n_2,n_3)` with :math:`n_1^2+n_2^2+n_3^2=n`.
The sum converges rapidly for the values of
:math:`\\lambda=M_\\pi L` relevant to the lattice ensembles; only a few
terms are needed in practice.  The implementation sums until the last
term is below ``rtol`` times the partial sum (or until ``nmax``).
"""

from functools import lru_cache

import numpy as np
from scipy.special import k1, kv


@lru_cache(maxsize=None)
def _multiplicities(nmax: int):
    """Return ``m[n]`` for ``0 <= n <= nmax`` (3-D integer-vector norms)."""
    mult = np.zeros(nmax + 1, dtype=np.int64)
    r = int(np.sqrt(nmax))
    for a in range(-r, r + 1):
        a2 = a * a
        for b in range(-r, r + 1):
            ab2 = a2 + b * b
            if ab2 > nmax:
                continue
            for c in range(-r, r + 1):
                n = ab2 + c * c
                if 0 < n <= nmax:
                    mult[n] += 1
    return mult


def multiplicity_3d(n: int) -> int:
    """Multiplicity ``m(n)`` of a 3-D integer vector with squared norm ``n``."""
    if n < 1:
        raise ValueError("n must be a positive integer")
    return int(_multiplicities(int(n))[int(n)])


# DOC-ID: g1-sum
def g1_tilde(lam, nmax: int = 1000, rtol: float = 1e-12):
    """Finite-volume function :math:`\\tilde g_1(\\lambda)` of Eq. (27).

    Parameters
    ----------
    lam : float or array_like
        Dimensionless argument :math:`\\lambda = M_\\pi L` (or the
        corresponding ChPT combination).  Must be positive.
    nmax : int, optional
        Largest squared norm ``n`` included in the sum.  The summation stops
        earlier once the last term is below ``rtol`` times the partial sum.
    rtol : float, optional
        Relative convergence tolerance.

    Returns
    -------
    float or ndarray
        The value(s) of :math:`\\tilde g_1(\\lambda)`, with the same shape as
        ``lam``.

    Notes
    -----
    The expression is the one used for the NLO finite-volume correction of
    the pion mass and decay constant (Eqs. (27)-(30) of arXiv:2104.06747).
    For the ensemble sizes used here :math:`\\lambda \\gtrsim 2`, so the sum is
    dominated by the first few multiplicities.
    """
    lam_arr = np.asarray(lam, dtype=float)
    scalar = lam_arr.ndim == 0
    if np.any(lam_arr <= 0.0):
        raise ValueError("lam must be strictly positive")
    if nmax < 1:
        raise ValueError("nmax must be a positive integer")

    mult = _multiplicities(int(nmax))

    def _one(x: float) -> float:
        total = 0.0
        for n in range(1, int(nmax) + 1):
            m = mult[n]
            if m == 0:
                continue
            root = np.sqrt(n)
            term = 4.0 * m * k1(root * x) / (root * x)
            total += term
            if n > 4 and abs(term) <= rtol * abs(total):
                break
        return total

    out = np.array([_one(float(x)) for x in lam_arr.ravel()])
    out = out.reshape(lam_arr.shape)
    return float(out) if scalar else out


# DOC-ID: g2-sum
def g2_tilde(lam, nmax: int = 1000, rtol: float = 1e-12):
    r"""Finite-volume function :math:`\tilde g_2(\lambda)` of Eq. (33).

    .. math::

        \tilde g_2(\lambda)
        = 4 \sum_{n=1}^{\infty}
          \frac{m(n)}{\sqrt n\,\lambda}
          \frac{K_2(\sqrt n\,\lambda)}{\sqrt n\,\lambda}.

    This is the companion of :func:`g1_tilde` in the CDH NNLO
    finite-volume formulae (Eqs. (31)-(32) of arXiv:2104.06747).
    """
    lam_arr = np.asarray(lam, dtype=float)
    scalar = lam_arr.ndim == 0
    if np.any(lam_arr <= 0.0):
        raise ValueError("lam must be strictly positive")
    if nmax < 1:
        raise ValueError("nmax must be a positive integer")

    mult = _multiplicities(int(nmax))

    def _one(x: float) -> float:
        total = 0.0
        for n in range(1, int(nmax) + 1):
            m = mult[n]
            if m == 0:
                continue
            root = np.sqrt(n)
            term = 4.0 * m * kv(2, root * x) / (root * x) ** 2
            total += term
            if n > 4 and abs(term) <= rtol * abs(total):
                break
        return total

    out = np.array([_one(float(x)) for x in lam_arr.ravel()])
    out = out.reshape(lam_arr.shape)
    return float(out) if scalar else out


# DOC-ID: xi-chpt
def xi_chpt(mpi_MeV, mpi_L, f_MeV=124.0, fpi_MeV=None):
    """ChPT expansion variable :math:`\\xi` of Eq. (46) of arXiv:2104.06747.

    The finite-volume correction is removed using the NLO expression

    .. math::

        \\Delta^\\pi_\\mathrm{FVE}(L)
        = -2\\xi_\\pi \\tilde g_1(M_\\pi L),
        \\qquad
        \\xi_\\pi = \\frac{M_\\pi^2}{(4\\pi f_\\pi)^2},

    and

    .. math::

        \\xi = \\frac{M_\\pi^2}{(4\\pi f)^2}
        \\frac{1}{[1-\\Delta^\\pi_\\mathrm{FVE}(L)/4]^2}.

    Parameters
    ----------
    mpi_MeV : float
        Pion mass in MeV.
    mpi_L : float
        Dimensionless product :math:`M_\\pi L`.
    f_MeV : float, optional
        Chiral-limit decay constant :math:`f` in MeV (default: 124.0 MeV,
        the ETMC 2021 average).
    fpi_MeV : float, optional
        Physical (finite-volume) pion decay constant in MeV entering
        :math:`\\xi_\\pi`.  Defaults to ``f_MeV``.

    Returns
    -------
    float
        The infinite-volume ChPT variable :math:`\\xi`.
    """
    if fpi_MeV is None:
        fpi_MeV = f_MeV
    xi_pi = (mpi_MeV / (4.0 * np.pi * fpi_MeV)) ** 2
    mpi_L_arr = np.asarray(mpi_L, dtype=float)
    if mpi_L_arr.ndim == 0:
        delta = (-2.0 * xi_pi * g1_tilde(float(mpi_L_arr))
                 if float(mpi_L_arr) > 0.0 else 0.0)
    else:
        delta = np.zeros_like(mpi_L_arr)
        mask = mpi_L_arr > 0.0
        if np.any(mask):
            delta[mask] = -2.0 * np.asarray(xi_pi)[mask] * \
                g1_tilde(mpi_L_arr[mask])
    out = (mpi_MeV / (4.0 * np.pi * f_MeV)) ** 2 / (1.0 - delta / 4.0) ** 2
    return float(out) if np.ndim(out) == 0 else out
