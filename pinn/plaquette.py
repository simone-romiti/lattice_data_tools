"""Plaquette observables and smoothness checks for PINN runs."""

from __future__ import annotations

import typing

import torch

from ..links.configuration import GaugeConfiguration
from ..links.loops import WilsonLoopsGenerator


def _plaquette_operator(U: GaugeConfiguration) -> torch.Tensor:
    """``O_b = <1 - Re Tr(P) / Nc>`` averaged over plaquettes, shape ``(B,)``."""
    P = WilsonLoopsGenerator.plaquettes(U=U)  # (B, L1..Ld, N_plaq, Nc, Nc)
    re_tr = torch.diagonal(P, dim1=-1, dim2=-2).sum(-1).real  # (B, ..., N_plaq)
    O = 1.0 - re_tr / float(U.Nc)
    return O.reshape(U.batch_size, -1).mean(dim=-1)


def plaquette_expectation(
    psi: typing.Callable[[GaugeConfiguration], torch.Tensor],
    cfgs: GaugeConfiguration,
    Nc: typing.Optional[int] = None,
) -> torch.Tensor:
    """``<P> = sum_b |psi_b|^2 O_b / sum_b |psi_b|^2``."""
    del Nc  # Nc is read from the configuration
    O = _plaquette_operator(cfgs)
    psi_val = psi(cfgs).reshape(cfgs.batch_size, -1)
    w = psi_val.real.pow(2).sum(dim=-1)
    return (w * O).sum() / w.sum().clamp_min(torch.finfo(w.dtype).tiny)


def plaquette_smoothness_check(
    history: torch.Tensor,
    eps_plaq: float = 0.05,
    n_sigma: float = 3.0,
) -> dict:
    """Flag jumps in ``<P>(beta)`` larger than ``max(eps_plaq, n_sigma*std(dP))``."""
    h = history.detach().double().reshape(-1)
    if h.numel() < 2:
        return {"pass": True, "jumps": [], "threshold": float(eps_plaq)}
    d = (h[1:] - h[:-1]).abs()
    sigma = float(d.std()) if d.numel() > 1 else 0.0
    threshold = max(float(eps_plaq), float(n_sigma) * sigma)
    jumps = [float(x) for x in d if float(x) > threshold]
    return {"pass": len(jumps) == 0, "jumps": jumps, "threshold": threshold}
