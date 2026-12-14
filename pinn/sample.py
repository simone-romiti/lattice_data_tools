"""Sampling of SU(N) gauge configurations for PINN wavefunctions.

Two samplers are provided:

* :func:`haar_configs` — independent uniform-Haar links (the unbiased
  strong-coupling distribution).  Cheap, but a poor proposal once the
  wavefunction concentrates near the classical minimum (beta >~ 0.5).
* :func:`langevin_configs` — Langevin evolution of a *log-density*
  ``log_p(U)`` (e.g. ``log|psi(U)|^2`` or ``beta**2 * sum Re Tr P``).
  This is the importance sampler recommended for beta > 0.

Both return a batched :class:`~lattice_data_tools.links.configuration.GaugeConfiguration`
with shape ``(n_configs, L1, ..., Ld, d, Nc, Nc)``.
"""

from __future__ import annotations

import typing

import torch

from ..links.configuration import GaugeConfiguration


def haar_configs(
    Nc: int,
    L_mu: typing.Sequence[int],
    n_configs: int,
    seed: int,
    dtype: torch.dtype = torch.complex128,
    device: typing.Union[str, torch.device] = "cpu",
    requires_grad: bool = False,
) -> GaugeConfiguration:
    """``n_configs`` independent Haar-random SU(Nc) configurations."""
    return GaugeConfiguration.from_hotstart(
        batchsize=int(n_configs),
        L_mu=[int(L) for L in L_mu],
        Nc=int(Nc),
        seed=int(seed),
        dtype=dtype,
        device=torch.device(device),
        requires_grad=requires_grad,
    )


def langevin_configs(
    log_p: typing.Callable[[GaugeConfiguration], torch.Tensor],
    U_init: GaugeConfiguration,
    eps: float,
    n_steps: int,
    seed: int,
    n_burn: int = 0,
    omeas: typing.Optional[typing.Callable] = None,
) -> GaugeConfiguration:
    """Evolve ``U`` under Langevin dynamics targeting ``p(U) ∝ exp(log_p(U))``.

    The update is ``dU = -eps * L_a log_p + sqrt(2 eps) eta`` with
    ``eta`` standard normal on the Lie algebra; see
    :class:`lattice_data_tools.links.langevin.LangevinDynamics`.

    ``log_p`` must return a tensor of shape ``(batchsize, 1)``.
    The returned configuration is detached; ``n_burn`` steps are discarded.
    """
    from ..links.langevin import LangevinDynamics

    if n_burn:
        dyn = LangevinDynamics(U=U_init, log_p=log_p)
        U = dyn.evolve(U=U_init, eps=float(eps), N=int(n_burn), seed=int(seed))["U"]
    else:
        U = U_init

    dyn = LangevinDynamics(U=U, log_p=log_p)
    out = dyn.evolve(
        U=U,
        eps=float(eps),
        N=int(n_steps),
        seed=int(seed) + int(n_burn),
        omeas=omeas if omeas is not None else (lambda i, U_i: None),
    )
    return out["U"].detach()


def wilson_log_p(beta_plaq: float) -> typing.Callable[[GaugeConfiguration], torch.Tensor]:
    """Return ``log_p(U) = beta_plaq * sum_plaq Re Tr P`` (classical proposal)."""
    from ..links.loops import WilsonLoopsGenerator

    def log_p(U: GaugeConfiguration) -> torch.Tensor:
        P = WilsonLoopsGenerator.plaquettes(U=U)
        re_tr = torch.diagonal(P, dim1=-1, dim2=-2).sum(-1).real
        return float(beta_plaq) * re_tr.reshape(U.batch_size, -1).sum(-1).reshape(-1, 1)

    return log_p
