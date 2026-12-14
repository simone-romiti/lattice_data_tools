import numpy as np
import pytest

from lattice_data_tools.bootstrap import (
    BootstrapSamples,
    uncorrelated_confs_to_bts,
    parametric_gaussian_bts,
    binning,
    binning_fixed_nbins,
    binning_weights,
)


def test_uncorrelated_confs_to_bts_shape():
    np.random.seed(42)
    data = np.random.normal(loc=0.0, scale=1.0, size=200)
    bts = uncorrelated_confs_to_bts(x=data, N_bts=100, seed=42)
    assert bts.shape == (101,), f"Expected shape (101,), got {bts.shape}"


def test_uncorrelated_confs_to_bts_mean():
    np.random.seed(42)
    true_mean = 5.0
    sigma = 1.0
    N = 200
    data = np.random.normal(loc=true_mean, scale=sigma, size=N)
    bts = uncorrelated_confs_to_bts(x=data, N_bts=100, seed=42)
    estimated_mean = bts.unbiased_mean()
    # unbiased mean should be close to true_mean within 3 sigma / sqrt(N)
    tolerance = 3.0 * sigma / np.sqrt(N)
    assert abs(estimated_mean - true_mean) < tolerance, (
        f"unbiased_mean {estimated_mean} not within {tolerance} of {true_mean}"
    )


def test_bootstrap_samples_error_blocks_numpy_mean():
    np.random.seed(42)
    data = np.random.normal(size=200)
    bts = uncorrelated_confs_to_bts(x=data, N_bts=100, seed=42)
    with pytest.raises(TypeError):
        np.mean(bts)


def test_parametric_gaussian_bts():
    bts = parametric_gaussian_bts(mean=5.0, error=0.1, N_bts=500, seed=99)
    # shape should be (501,): 500 samples + 1 mean
    assert bts.shape == (501,), f"Expected shape (501,), got {bts.shape}"
    assert abs(bts.unbiased_mean() - 5.0) < 0.05, (
        f"unbiased_mean {bts.unbiased_mean()} not close to 5.0"
    )


def test_binning():
    np.random.seed(0)
    arr = np.random.normal(size=100)
    binned = binning(arr, bin_size=2)
    assert binned.shape[0] == 50, f"Expected 50 bins, got {binned.shape[0]}"


def test_bootstrap_bias():
    np.random.seed(7)
    data = np.random.normal(loc=3.0, scale=0.5, size=200)
    bts = uncorrelated_confs_to_bts(x=data, N_bts=100, seed=42)
    b = bts.bias()
    assert b is not None
    assert isinstance(b, (float, np.floating, np.ndarray))


def test_binning_weights_fractional_example():
    weights = binning_weights(19, 3)
    expected = np.zeros((3, 19))
    expected[0, :6] = 1.0
    expected[0, 6] = 1.0 / 3.0
    expected[1, 6] = 2.0 / 3.0
    expected[1, 7:12] = 1.0
    expected[1, 12] = 2.0 / 3.0
    expected[2, 12] = 1.0 / 3.0
    expected[2, 13:] = 1.0
    np.testing.assert_allclose(weights, expected)
    np.testing.assert_allclose(weights.sum(axis=1), np.full(3, 19.0 / 3.0))


def test_binning_fixed_nbins_weighted_average():
    data = np.arange(19.0)
    weights = binning_weights(19, 3)
    binned = binning_fixed_nbins(data, 3)
    expected = np.array([np.average(data, weights=w) for w in weights])
    np.testing.assert_allclose(binned, expected)
    assert binned.shape == (3,)


def test_binning_fixed_nbins_matches_integer_binning():
    rng = np.random.default_rng(1234)
    data = rng.normal(size=120)
    for bin_size in (2, 3, 4, 5, 6, 10):
        n_bins = data.shape[0] // bin_size
        np.testing.assert_allclose(
            binning_fixed_nbins(data, n_bins),
            binning(data, bin_size),
        )


def test_binning_fixed_nbins_2d_shape():
    data = np.arange(60.0).reshape(20, 3)
    binned = binning_fixed_nbins(data, 7)
    assert binned.shape == (7, 3)


@pytest.mark.parametrize("n_bins", [0, -1, 21])
def test_binning_fixed_nbins_invalid(n_bins):
    with pytest.raises(ValueError):
        binning_fixed_nbins(np.arange(20.0), n_bins)

