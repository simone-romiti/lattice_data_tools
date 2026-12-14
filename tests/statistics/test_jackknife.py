import numpy as np
import pytest

from lattice_data_tools.jackknifes import JackknifeSamples


def test_uncorrelated_confs_to_jkf_shape():
    np.random.seed(42)
    data = np.random.normal(loc=0.0, scale=1.0, size=200)
    jkf = JackknifeSamples.from_uncorrelated_confs(x=data, N_jkf=10)
    assert jkf.shape == (10,), f"Expected shape (10,), got {jkf.shape}"


def test_jackknife_mean():
    np.random.seed(42)
    true_mean = 3.0
    data = np.random.normal(loc=true_mean, scale=1.0, size=200)
    jkf = JackknifeSamples.from_uncorrelated_confs(x=data, N_jkf=10)
    estimated_mean = jkf.mean()
    assert abs(estimated_mean - true_mean) < 0.5, (
        f"Jackknife mean {estimated_mean} not close to {true_mean}"
    )


def test_jackknife_error():
    np.random.seed(42)
    data = np.random.normal(loc=0.0, scale=1.0, size=200)
    jkf = JackknifeSamples.from_uncorrelated_confs(x=data, N_jkf=10)
    err = jkf.error()
    assert err > 0.0, f"Expected positive error, got {err}"


def test_jackknife_blocks_numpy_mean():
    np.random.seed(42)
    data = np.random.normal(size=200)
    jkf = JackknifeSamples.from_uncorrelated_confs(x=data, N_jkf=10)
    with pytest.raises(TypeError):
        np.mean(jkf)


def test_jackknife_fixed_nbins_matches_integer():
    rng = np.random.default_rng(1234)
    data = rng.normal(size=120)
    N_jkf = 24
    jkf_int = JackknifeSamples.from_uncorrelated_confs(data, N_jkf=N_jkf)
    jkf_fixed = JackknifeSamples.from_uncorrelated_confs_fixed_nbins(
        data, n_bins=N_jkf
    )
    np.testing.assert_allclose(jkf_fixed, jkf_int)


def test_jackknife_fixed_nbins_fractional_shape_and_error():
    rng = np.random.default_rng(7)
    data = rng.normal(size=19)
    jkf = JackknifeSamples.from_uncorrelated_confs_fixed_nbins(data, n_bins=3)
    assert jkf.shape == (3,)
    assert jkf.error() > 0.0
    # The mean of the three leave-one-bin estimates is finite and close to the
    # original mean for this symmetric binning.
    assert abs(jkf.mean() - data.mean()) < 0.5


def test_jackknife_fixed_nbins_2d_shape():
    data = np.arange(60.0).reshape(20, 3)
    jkf = JackknifeSamples.from_uncorrelated_confs_fixed_nbins(data, n_bins=7)
    assert jkf.shape == (7, 3)

