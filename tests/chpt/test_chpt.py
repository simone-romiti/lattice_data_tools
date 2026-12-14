"""Tests for the ChPT finite-volume functions."""

import numpy as np
import pytest

from lattice_data_tools.chpt import g1_tilde, g2_tilde


@pytest.mark.parametrize("func", [g1_tilde, g2_tilde])
@pytest.mark.parametrize("lam", [2.0, 3.0, 5.0, 10.0])
def test_g_tilde_converges_with_nmax(func, lam):
    low = func(lam, nmax=120)
    high = func(lam, nmax=800, rtol=1e-14)
    assert high == pytest.approx(low, rel=1e-7)


@pytest.mark.parametrize("func", [g1_tilde, g2_tilde])
def test_g_tilde_vector_input_and_sign(func):
    lam = np.array([2.0, 3.0, 5.0, 10.0])
    vals = func(lam)
    assert vals.shape == lam.shape
    assert np.all(vals > 0.0)
    assert np.all(np.diff(vals) < 0.0)


@pytest.mark.parametrize("func", [g1_tilde, g2_tilde])
def test_g_tilde_rejects_bad_argument(func):
    with pytest.raises(ValueError):
        func(0.0)
    with pytest.raises(ValueError):
        func(-1.0)
