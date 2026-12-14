"""Fresh-configuration verification for PINN eigenstates.

A trained eigenstate must reproduce its energy on configurations that were
*not* used for training.  These helpers implement that check (and the
``beta = 0`` analytic truth test) with the real sampler in
:mod:`lattice_data_tools.pinn.sample`.
"""

from __future__ import annotations

import typing

import torch

from ..links.configuration import GaugeConfiguration
from .sample import haar_configs, langevin_configs


def local_energies(
    psi: typing.Callable[[GaugeConfiguration], torch.Tensor],
    H: typing.Any,
    U: GaugeConfiguration,
) -> torch.Tensor:
    """Per-configuration local energy ``<psi|H|psi> / <psi|psi>`` (real)."""
    psi_val = psi(U).reshape(U.batch_size, -1)
    H_psi = H.H_psi(psi, U).reshape(U.batch_size, -1)
    num = (psi_val.conj() * H_psi).real.sum(dim=-1)
    den = (psi_val.conj() * psi_val).real.sum(dim=-1).clamp_min(
        torch.finfo(psi_val.real.dtype).tiny
    )
    return num / den


def fresh_config_verification(
    psi: typing.Callable[[GaugeConfiguration], torch.Tensor],
    H: typing.Any,
    E: float,
    Nc: int,
    L_mu: typing.Sequence[int],
    n_fresh: int = 20,
    seed: int = 0,
    beta: float = 0.0,
    eps_eh_fresh: float = 1e-3,
    configs_type: str = "haar",
    U_fresh: typing.Optional[GaugeConfiguration] = None,
) -> dict:
    """Check ``|<H>_fresh - E| < eps_eh_fresh`` on new configurations.

    ``U_fresh`` may be supplied (e.g. a Langevin sample from ``log|psi|^2``);
    otherwise fresh Haar configurations are drawn with ``seed``.
    Returns a dict with the gate flag, the mean/std local energy and the
    absolute difference from ``E``.
    """
    if U_fresh is None:
        U_fresh = haar_configs(Nc=Nc, L_mu=L_mu, n_configs=n_fresh, seed=seed)

    H.set_beta(float(beta))
    E_loc = local_energies(psi, H, U_fresh)
    mean_e = float(E_loc.mean())
    std_e = float(E_loc.std()) if E_loc.numel() > 1 else 0.0
    return {
        "verified": abs(mean_e - float(E)) < float(eps_eh_fresh),
        "configs_type": configs_type,
        "n_fresh": int(U_fresh.batch_size),
        "E_fresh": mean_e,
        "std_Hloc": std_e,
        "|E - E_fresh|": abs(mean_e - float(E)),
        "beta": float(beta),
    }


def gate_a_truth_test(
    psi: typing.Callable[[GaugeConfiguration], torch.Tensor],
    H: typing.Any,
    E: float,
    Nc: int,
    L_mu: typing.Sequence[int],
    n_configs: int = 8,
    seed: int = 0,
    atol: float = 1e-6,
) -> dict:
    """At ``beta = 0`` check ``H_E psi = E psi`` on sampled configurations.

    This is the analytic strong-coupling truth test: the seeded state must be
    an exact eigenstate of the electric Hamiltonian, so the residual must
    vanish to machine precision.
    """
    U = haar_configs(Nc=Nc, L_mu=L_mu, n_configs=n_configs, seed=seed)
    H.set_beta(0.0)
    psi_val = psi(U).reshape(U.batch_size, -1)
    H_psi = H.H_psi(psi, U).reshape(U.batch_size, -1)
    res = (H_psi - float(E) * psi_val).abs().max().item()
    return {"pass": bool(res < atol), "max_residual": float(res), "atol": float(atol)}
