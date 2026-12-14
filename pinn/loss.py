"""Losses for SU(N) PINN wavefunction optimisation.

All losses are written for a *real* network output wrapped as complex128 with
zero imaginary part, but they keep the `.real` so the same code also works for
a genuinely complex wavefunction.

Shapes: ``psi`` and ``H_psi`` are tensors whose last axis enumerates the
sampled configurations (or whose config axis is the only axis); the loss is
the mean over configurations.
"""

from __future__ import annotations

import torch


def _mean_over_configs(x: torch.Tensor) -> torch.Tensor:
    """Average over every axis but the leading batch axis (identity if 1-D)."""
    if x.dim() <= 1:
        return x.mean()
    return x.reshape(x.shape[0], -1).mean(dim=-1)


def se_residue_loss(
    psi: torch.Tensor,
    H_psi: torch.Tensor,
    E: float,
    configs_type: str = "haar",
) -> torch.Tensor:
    """Normalised Schroedinger-equation residual ``<|(H - E) psi|^2>``.

    Parameters
    ----------
    psi : tensor
        Wavefunction values on the sampled configurations.
    H_psi : tensor
        ``H psi`` on the same configurations.
    E : float
        Energy used in the residual (Rayleigh quotient or current estimate).
    configs_type : {"haar", "langevin"}
        Only affects the reduction: Langevin samples are *not* reweighted
        here (reweighting is the caller's job).

    Notes
    -----
    For a real wavefunction the residual is evaluated on ``psi.real`` exactly
    as before; do NOT switch to ``|psi|^2`` (that was a known instability).
    """
    key = configs_type.lower()
    if key not in ("haar", "langevin"):
        raise ValueError(f"Unknown configs_type: {configs_type!r}")
    res = (H_psi - E) * psi.real
    return (res.pow(2)).mean()


def normalization_loss(
    psi: torch.Tensor,
    psi_old: torch.Tensor,
    reweighting: bool = True,
) -> torch.Tensor:
    """``(<psi|psi> - 1)^2`` with optional importance reweighting.

    If ``reweighting`` and ``psi_old`` differ from ``psi``, the samples are
    interpreted as drawn from ``|psi_old|^2`` and the norm is estimated with
    weights ``|psi_old|^2 / mean(|psi_old|^2)``.  With ``psi_old == psi`` the
    weights are uniform and the result is the plain norm loss.
    """
    real_norm = psi.real.pow(2).mean()
    if reweighting:
        w = psi_old.real.pow(2)
        w = w / w.mean().clamp_min(torch.finfo(w.dtype).tiny)
        real_norm = (psi.real.pow(2) * w).mean()
    return (real_norm - 1.0).pow(2)


def total_loss(L_se: torch.Tensor, L_norm: torch.Tensor, w_norm: float = 1.0) -> torch.Tensor:
    """``L_se + w_norm * L_norm``."""
    return L_se + w_norm * L_norm
