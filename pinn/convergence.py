"""Plateau / convergence diagnostics for the adiabatic PINN pipeline.

The gate is deliberately conservative: a plateau is declared only when the
energy has stopped moving, the residual is below threshold and the learning
rate has been exhausted or the loss is flat.  The status strings are the ones
used by the PINN SOP.
"""

from __future__ import annotations

import math
import typing

import torch

PLATEAU_REACHED = "PLATEAU_REACHED"
CONTINUE_TRAINING = "CONTINUE_TRAINING"
STUCK = "STUCK"
NOT_CONVERGED = "NOT_CONVERGED"
LOSS_STILL_DECREASING = "LOSS_STILL_DECREASING"


def _slope(y: torch.Tensor) -> float:
    y = y.detach().double().reshape(-1)
    n = y.numel()
    if n < 2:
        return 0.0
    x = torch.arange(n, dtype=y.dtype)
    x = x - x.mean()
    return float((x * (y - y.mean())).sum() / (x * x).sum())


def check_plateau(
    beta: float,
    E_traj: torch.Tensor,
    H_E_traj: torch.Tensor,
    LSE_traj: torch.Tensor,
    lr_now: float,
    min_lr: float,
    E_current: float,
    HE_mean: float,
    L_total_traj: typing.Optional[torch.Tensor] = None,
    eps_loss: float = 1e-6,
    eps_EH: float = 1e-3,
    eps_slope: float = 1e-5,
    eps_fluct: float = 0.02,
    eps_res: float = 5e-3,
    n_last: int = 50,
    min_epochs: int = 200,
    max_epochs_hard: int = 5000,
) -> str:
    """Return one of ``PLATEAU_REACHED``, ``CONTINUE_TRAINING``, ``STUCK``,
    ``NOT_CONVERGED`` or ``LOSS_STILL_DECREASING``.

    Parameters are the trajectory histories of the energy, the electric
    expectation, the SE-residual loss and (optionally) the total loss.
    ``beta`` is accepted for bookkeeping and does not enter the decision.
    """
    del beta  # bookkeeping only
    E_hist = E_traj.detach().double().reshape(-1)
    step_count = int(E_hist.numel())
    if step_count < max(2, min_epochs):
        return CONTINUE_TRAINING

    window = E_hist[-min(n_last, step_count):]
    slope_E = _slope(window)
    mean_relative_res = 0.0
    if L_total_traj is not None:
        L = L_total_traj.detach().double().reshape(-1)[-min(n_last, step_count):]
        mean_relative_res = float(L.abs().mean())

    def loss_decreasing() -> bool:
        L = LSE_traj.detach().double().reshape(-1)
        if L.numel() < 4:
            return False
        return _slope(L[-min(n_last, L.numel()):]) < -float(eps_loss)

    # (a) energy consistent with the Langevin expectation value and flat,
    # (b) residual below threshold.
    if abs(float(E_current) - float(HE_mean)) < eps_EH and abs(slope_E) < eps_slope:
        if mean_relative_res > eps_res:
            return NOT_CONVERGED
        if float(window.std()) > eps_fluct * max(abs(float(window.mean())), 1e-12):
            return NOT_CONVERGED
        return PLATEAU_REACHED

    if loss_decreasing():
        return LOSS_STILL_DECREASING

    if lr_now <= min_lr or step_count >= max_epochs_hard:
        return STUCK

    return CONTINUE_TRAINING
