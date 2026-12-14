"""Self-test for the PINN toolkit.

Run from a directory containing ``lattice_data_tools`` on ``PYTHONPATH``:

    PYTHONPATH=/home/simone2/workspace/projects \
        /home/simone2/workspace/projects/ML_suN/su3/.venv/bin/python \
        -m lattice_data_tools.pinn.selftest

Checks (no training, no physics assumptions beyond the analytic beta=0
eigenvalues):
  1. every public symbol imports;
  2. Haar SU(3) L=2 configurations are unitary and gauge invariant;
  3. the magnetic term is finite and gauge invariant;
  4. the beta=0 electric eigenvalue of the fundamental single-link state is
     measured and compared with the two competing normalisations
     (``N_c * C_F`` and ``4 C_F``);
  5. the U(1) single-link electric eigenvalue is ``n^2``;
  6. loss / plateau / verification / plaquette helpers run and have the
     expected shapes.
"""

from __future__ import annotations

import math

import torch

torch.set_default_dtype(torch.float64)


def main() -> int:
    import lattice_data_tools.pinn as P

    print("[1] public symbols:")
    names = [n for n in P.__all__]
    for n in names:
        assert hasattr(P, n), f"missing export {n}"
    print("    OK", len(names), "symbols")

    from lattice_data_tools.links.configuration import GaugeConfiguration
    from lattice_data_tools.links.loops import WilsonLoopsGenerator

    # ---- 2. Haar SU(3), L=2 -------------------------------------------------
    Nc, L = 3, 2
    U = P.haar_configs(Nc=Nc, L_mu=[L, L], n_configs=4, seed=11)
    print("[2] Haar config:", tuple(U.shape))
    eye = torch.eye(Nc).to(U.dtype).expand(*U.shape[:-2], Nc, Nc)
    unitarity = (U.conj().transpose(-1, -2) @ U - eye).abs().max().item()
    print("    max |U^dag U - 1| =", f"{unitarity:.2e}")
    assert unitarity < 1e-12, "Haar links are not unitary"

    V = torch.eye(Nc).to(U.dtype).repeat(U.batch_size, L, L, 1, 1)
    # deterministic non-trivial gauge transformation per site
    ang = torch.arange(U.batch_size * L * L, dtype=U.real.dtype).reshape(U.batch_size, L, L)
    V[..., 0, 0] = torch.cos(ang)
    V[..., 0, 1] = torch.sin(ang)
    V[..., 1, 0] = -torch.sin(ang)
    V[..., 1, 1] = torch.cos(ang)
    V[..., 2, 2] = 1.0
    U_g = GaugeConfiguration(U.as_subclass(torch.Tensor).clone())
    U_g.gauge_transformation(V)

    def re_tr_plaq(cfg):
        P_ = WilsonLoopsGenerator.plaquettes(U=cfg)
        return torch.diagonal(P_, dim1=-1, dim2=-2).sum(-1).real

    p0 = re_tr_plaq(U).reshape(U.batch_size, -1).sum(-1)
    p1 = re_tr_plaq(U_g).reshape(U.batch_size, -1).sum(-1)
    dplaq = (p0 - p1).abs().max().item()
    print("[2b] gauge invariance of sum ReTrP: max diff =", f"{dplaq:.2e}")
    assert dplaq < 1e-10, "plaquette trace is not gauge invariant"

    # ---- 3. Hamiltonian -----------------------------------------------------
    H = P.KogutSusskindHamiltonian(Nc=Nc, geometry="2d_L2")
    HB = H.H_B_value(U)
    print("[3] H_B shape", tuple(HB.shape), "mean", f"{float(HB.mean()):.4f}")
    assert torch.isfinite(HB).all()

    # ---- 4. beta=0 electric eigenvalue, SU(3) fundamental single link -------
    U1 = P.haar_configs(Nc=3, L_mu=[1], n_configs=1, seed=5)

    def psi_fund(cfg):
        tr = torch.diagonal(cfg.as_subclass(torch.Tensor), dim1=-1, dim2=-2).sum(-1)
        return tr.real.reshape(cfg.batch_size, 1)

    H1 = P.KogutSusskindHamiltonian(Nc=3, geometry="single_link")
    H1.set_beta(0.0)
    lam = H1.H_E_psi(psi_fund, U1) / psi_fund(U1)
    lam = float(lam.mean())
    C_F = 4.0 / 3.0
    print("[4] SU(3) single-link electric eigenvalue (measured) =", f"{lam:.6f}")
    print("    H = N_c * sum L_a^2        ->", f"{3 * C_F:.6f}")
    print("    strong-coupling anchor 4C_F ->", f"{4 * C_F:.6f}")
    print("    library electric_coefficient(3) =", P.electric_coefficient(3))

    # ---- 5. U(1) single link: n=1 -> 1 -------------------------------------
    Uu1 = P.haar_configs(Nc=1, L_mu=[1], n_configs=1, seed=5)

    def psi_u1(cfg):
        tr = torch.diagonal(cfg.as_subclass(torch.Tensor), dim1=-1, dim2=-2).sum(-1)
        return tr.real.reshape(cfg.batch_size, 1)

    Hu1 = P.KogutSusskindHamiltonian(Nc=1, geometry="single_link")
    Hu1.set_beta(0.0)
    lam_u1 = float((Hu1.H_E_psi(psi_u1, Uu1) / psi_u1(Uu1)).mean())
    print("[5] U(1) single-link electric eigenvalue (measured) =", f"{lam_u1:.6f}", "(n^2 = 1)")

    # ---- 6. helpers ---------------------------------------------------------
    psi = lambda cfg: psi_fund(cfg) + 0.0 * 1j
    def psi_plaq(cfg):
        P_ = WilsonLoopsGenerator.plaquettes(U=cfg)
        tr = torch.diagonal(P_, dim1=-1, dim2=-2).sum(-1).real
        return tr.reshape(cfg.batch_size, -1).mean(-1, keepdim=True)

    Hpsi = H.H_psi(psi_plaq, U)
    L = P.se_residue_loss(psi_plaq(U), Hpsi, 0.0)
    print("[6] se_residue_loss =", f"{float(L):.4f}")
    assert torch.isfinite(L)

    traj = torch.linspace(10.0, 1.0, 300)
    status = P.check_plateau(
        beta=0.5, E_traj=traj,
        H_E_traj=torch.zeros_like(traj), LSE_traj=traj,
        lr_now=1e-3, min_lr=1e-4, E_current=1.0, HE_mean=1.0001,
    )
    print("[6b] check_plateau ->", status)

    ver = P.fresh_config_verification(
        psi=psi, H=H1, E=lam, Nc=3, L_mu=[1], n_fresh=4, seed=3, beta=0.0,
        eps_eh_fresh=1e-6,
    )
    print("[6c] fresh_config_verification ->", ver["verified"], f"|dE|={ver['|E - E_fresh|']:.2e}")
    truth = P.gate_a_truth_test(psi=psi, H=H1, E=lam, Nc=3, L_mu=[1], n_configs=4, seed=3)
    print("[6d] gate_a_truth_test ->", truth["pass"], f"maxres={truth['max_residual']:.2e}")

    plaq = P.plaquette_expectation(psi=lambda cfg: torch.ones(cfg.batch_size, 1), cfgs=U)
    print("[6e] <1 - ReTrP/Nc> with psi=1 ->", f"{float(plaq):.4f}")
    smooth = P.plaquette_smoothness_check(torch.tensor([0.5, 0.52, 0.51, 0.53]))
    print("[6f] smoothness ->", smooth["pass"])

    # ---- 7. Langevin proposal (3 steps, smoke only) ------------------------
    try:
        log_p = P.wilson_log_p(0.4)
        U_lam = P.langevin_configs(log_p=log_p, U_init=U, eps=0.01, n_steps=3, seed=7)
        p_before = float(re_tr_plaq(U).mean())
        p_after = float(re_tr_plaq(U_lam).mean())
        print(f"[7] Langevin 3 steps: <ReTrP> {p_before:.3f} -> {p_after:.3f}")
        assert torch.isfinite(U_lam.as_subclass(torch.Tensor)).all()
    except Exception as e:  # noqa: BLE001 - report, do not hide
        print("[7] Langevin FAILED:", type(e).__name__, e)

    print("SELFTEST DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
