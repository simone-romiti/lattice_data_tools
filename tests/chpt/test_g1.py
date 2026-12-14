"""Tests for the finite-volume ChPT function ``g1_tilde``."""

import numpy as np
import pytest

from lattice_data_tools.chpt import g1_tilde, multiplicity_3d


def test_multiplicity_3d_known_values():
    # Number of integer triples with n1^2+n2^2+n3^2 = n.
    assert [multiplicity_3d(n) for n in range(1, 7)] == [6, 12, 8, 6, 24, 24]
    assert multiplicity_3d(7) == 0


@pytest.mark.parametrize("lam,n_low", [(2.0, 100), (3.0, 50),
                                        (5.0, 30), (10.0, 20)])
def test_g1_tilde_converges_with_nmax(lam, n_low):
    """The infinite sum is saturated by a modest number of terms."""
    low = g1_tilde(lam, nmax=n_low)
    high = g1_tilde(lam, nmax=500)
    assert high == pytest.approx(low, rel=1e-7)


def test_g1_tilde_tolerance_is_reached():
    """A tighter tolerance gives the same value for a large enough nmax."""
    default = g1_tilde(3.0, nmax=500, rtol=1e-12)
    tight = g1_tilde(3.0, nmax=1000, rtol=1e-14)
    assert tight == pytest.approx(default, rel=1e-10)


def test_g1_tilde_vector_input_and_monotonicity():
    lam = np.array([2.0, 3.0, 5.0, 10.0])
    vals = g1_tilde(lam)
    assert vals.shape == lam.shape
    assert np.all(vals > 0.0)
    assert np.all(np.diff(vals) < 0.0)


def test_g1_tilde_rejects_nonpositive_argument():
    with pytest.raises(ValueError):
        g1_tilde(0.0)
    with pytest.raises(ValueError):
        g1_tilde(-1.0)
