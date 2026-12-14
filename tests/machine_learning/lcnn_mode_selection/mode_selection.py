"""
Mode selection test of the Lattice Convolutional Neural Network (L-CNN)

https://arxiv.org/pdf/2012.12901
https://arxiv.org/pdf/2401.06481

What is tested
--------------
A simple, solid base: at each L-CNN depth (one layer added at a
time), the channel outputs are fitted by a linear combination to a
known Wilson loop of a 2D pure-gauge system (plaquette 1x1 and
rectangles 2x1, 2x2). The fit quality measures whether the
gauge-invariant modes of the target loop are contained in the span of
the channels: this is the mode selection property of the convolution.

Protocol
--------
1. Draw an ensemble of independent hot-start configurations of a 2D
   SU(3) lattice.
2. Compute the target Wilson loops as lattice averages of Re Tr.
3. Feed the configurations through the L-CNN with random layer
   parameters (fixed seed, same convention as the other L-CNN tests):
     depth 0: input locally-covariant variables W[U]
     depth 1: + L-Conv
     depth 2: + L-Bilin
     depth 3: + L-Act
     depth 4: + L-Exp
4. At each depth, fit a linear combination of the channel outputs
   (lattice averages of Re Tr) to each target loop by least squares,
   on a 80/20 train/test split.
5. The train and test R^2 of each fit are reported in a table and as a
   heatmap.

Expected pattern
----------------
The 1x1 plaquette is contained in the input variables, so it is fitted
at every depth. The rectangles are not: the convolution is linear in
the loop variables and cannot generate them, while the bilinear
products of the shifted loops do. The heatmap therefore shows the
rectangles being selected as the nonlinear layers are added.

Usage
-----
python mode_selection.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # parent of the repository: makes `import lattice_data_tools` work
import lattice_data_tools.links.suN as suN
from lattice_data_tools.links.configuration import GaugeConfiguration
from lattice_data_tools.links.loops import WilsonLoopsGenerator as WLG
from lattice_data_tools.links.parallel_transport import get_ParallelTransporters
from lattice_data_tools.machine_learning.lcnn import LCNN

# ------------------------------ parameters ---------------------------------

B = 100         # number of independent configurations (minimal)
L = 6            # lattice extent in each direction (minimal)
D = 2            # number of dimensions
NC = 3           # number of colors
K = 2            # parallel transporters up to length K (2x2 loops need K>=2)
N_OUT = 8        # number of channels at each L-CNN layer (minimal)
SEED = 20260504  # generator seed (same convention as the other L-CNN tests)
TRAIN_FRAC = 0.8 # train/test split

DEVICE = torch.device("cpu")
DTYPE = torch.complex128

TARGETS = [("plaquette 1x1", 1, 1), ("rectangle 2x1", 2, 1), ("rectangle 2x2", 2, 2)]
DEPTHS = ["W[U] (input)", "+ L-Conv", "+ L-Bilin", "+ L-Act", "+ L-Exp"]


# ------------------------------ Wilson loops --------------------------------


def wilson_loop(U: GaugeConfiguration, a: int, b: int):
    """
    a x b Wilson loop in the (mu,nu) plane of a 2D lattice, with the
    convention of WilsonLoopsGenerator.plaquettes (U stored as
    (B, L1, L2, d, Nc, Nc)).

    The loop starts at x, walks a steps along mu, then b steps along nu,
    and closes backwards. For a=b=1 it reduces to the plaquette.
    """
    mu, nu = 0, 1
    dim_mu = 1  # lattice dimension of mu in the full tensor (batch at 0)
    dim_nu = 2

    U_mu = U[..., mu, :, :]
    U_nu = U[..., nu, :, :]

    # a-step line along mu: L^a_mu(x) = prod_{i=0}^{a-1} U_mu(x+i*mu)
    Lm = U_mu
    for i in range(1, a):
        Lm = Lm @ torch.roll(U_mu, -i, dims=dim_mu)

    # b-step line along nu: M^b_nu(x) = prod_{j=0}^{b-1} U_nu(x+j*nu)
    M = U_nu
    for j in range(1, b):
        M = M @ torch.roll(U_nu, -j, dims=dim_nu)

    # R_{a x b}(x) = L(x) M(x+a*mu) [L(x+b*nu)]^dagger [M(x)]^dagger
    M_shift = torch.roll(M, -a, dims=dim_mu)
    L_shift = torch.roll(Lm, -b, dims=dim_nu)
    R = Lm @ M_shift @ L_shift.adjoint() @ M.adjoint()
    return R


def target_values(U: GaugeConfiguration, a: int, b: int):
    """Lattice average of Re Tr of the a x b Wilson loop, per configuration."""
    R = wilson_loop(U, a, b)
    vals = suN.get_ReTr(R)  # (B, L1, L2)
    return vals.mean(dim=(1, 2))


# ------------------------------ features ------------------------------------


def channel_features(W):
    """
    Lattice averages of Re Tr of each channel.

    W: (B, L1, L2, N_ch, Nc, Nc) -> (B, N_ch)
    """
    tr = suN.get_ReTr(W.detach())  # (B, L1, L2, N_ch)
    return tr.mean(dim=(1, 2))


def features_at_depth(depth_idx, params, chain):
    """
    Channel features at the given depth, with the given layer parameters.

    depth_idx: 0 input, 1 +conv, 2 +bilin, 3 +act, 4 +exp
    params: dict with complex tensors omega, alpha, beta
    """
    U, U_PT, W, Wprime, lcnn = chain

    if depth_idx == 0:
        Wd = W
    elif depth_idx == 1:
        Wd = lcnn.L_conv(Wprime=Wprime, omega=params["omega"])
    elif depth_idx == 2:
        W_conv = lcnn.L_conv(Wprime=Wprime, omega=params["omega"])
        Wd = lcnn.L_Bilin(W=W_conv, Wprime=W_conv, alpha=params["alpha"])
    elif depth_idx == 3:
        W_conv = lcnn.L_conv(Wprime=Wprime, omega=params["omega"])
        W_bilin = lcnn.L_Bilin(W=W_conv, Wprime=W_conv, alpha=params["alpha"])
        Wd = lcnn.L_act(U=U, W=W_bilin)
    elif depth_idx == 4:
        W_conv = lcnn.L_conv(Wprime=Wprime, omega=params["omega"])
        W_bilin = lcnn.L_Bilin(W=W_conv, Wprime=W_conv, alpha=params["alpha"])
        W_act = lcnn.L_act(U=U, W=W_bilin)
        EU = lcnn.L_exp(U=U, W=W_act, beta=params["beta"])
        Wd = lcnn.get_W(U=EU)
    else:
        raise ValueError(depth_idx)

    tr = suN.get_ReTr(Wd)  # (B, L1, L2, N_ch)
    return tr.mean(dim=(1, 2))


def random_params(depth_idx, n_in, seed):
    """
    Random layer parameters (complex, matching the configuration dtype),
    fixed seed. The generators of the LCNN class return real arrays;
    the layer einsums need the complex dtype, so cast here.
    """
    torch.manual_seed(seed)
    params = {}
    if depth_idx >= 1:
        omega = (torch.rand(N_OUT, n_in, 2, 2 * K + 1) / (n_in * 2 * (2 * K + 1))).to(DTYPE)
        params["omega"] = omega
    if depth_idx >= 2:
        alpha = (torch.randn(N_OUT, N_OUT, N_OUT) / N_OUT ** 2).to(DTYPE)
        params["alpha"] = alpha
    if depth_idx >= 4:
        beta = (torch.rand(2, N_OUT) / N_OUT).to(DTYPE)
        params["beta"] = beta
    return params


# ------------------------------ linear fit ----------------------------------


def lstsq_r2(X: np.ndarray, y: np.ndarray, train_frac: float = 0.8, seed: int = 0):
    """
    Least-squares fit of X (n x d) to y (n) on the train split;
    returns (train R^2, test R^2). Columns of X are standardized.
    """
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_train = int(train_frac * n)
    train, test = idx[:n_train], idx[n_train:]

    mu, sd = X[train].mean(axis=0), X[train].std(axis=0) + 1e-12
    Xs = (X - mu) / sd

    Xtr = np.column_stack([Xs[train], np.ones(len(train))])
    coef, *_ = np.linalg.lstsq(Xtr, y[train], rcond=None)

    def r2(ind):
        pred = Xs[ind] @ coef[:-1] + coef[-1]
        ss_res = np.sum((y[ind] - pred) ** 2)
        ss_tot = np.sum((y[ind] - y[ind].mean()) ** 2)
        return 1.0 - ss_res / ss_tot

    return r2(train), r2(test)


# ------------------------------ main -----------------------------------------

def main():
    print("=" * 60)
    print("L-CNN mode selection: layer-by-layer fit to Wilson loops")
    print("=" * 60)

    torch.manual_seed(seed=SEED)

    t0 = time.time()
    U = GaugeConfiguration.from_hotstart(
        batchsize=B, L_mu=[L] * D, Nc=NC, seed=SEED,
        dtype=DTYPE, device=DEVICE, requires_grad=False,
    )
    print(f"ensemble: {B} configurations, {D}D lattice {L}x{L}, SU({NC}), "
          f"hot start ({time.time() - t0:.1f} s)")

    # sanity: the 1x1 loop must reproduce the library plaquettes exactly
    diff = (wilson_loop(U, 1, 1) - WLG.plaquettes(U).squeeze(-3)).abs().max()
    assert diff == 0, f"1x1 loop does not match the plaquettes: {diff}"
    print("sanity: 1x1 loop matches the library plaquettes exactly")

    # targets
    y = {}
    for name, a, b in TARGETS:
        y[name] = target_values(U, a, b).numpy()
        print(f"target {name}: mean {y[name].mean():.4f}, std {y[name].std():.4f}")

    # chain (precomputed, parameter-independent parts)
    lcnn = LCNN(U=U, K=K)
    U_PT = get_ParallelTransporters(U=U, K=K)
    W = lcnn.get_W(U=U)
    Wprime = lcnn.get_Wprime(U=U, U_PT=U_PT, W=W)
    chain = (U, U_PT, W, Wprime, lcnn)

    # fits
    r2_train = np.zeros((len(TARGETS), len(DEPTHS)))
    r2_test = np.zeros((len(TARGETS), len(DEPTHS)))
    for j, depth in enumerate(DEPTHS):
        params = random_params(max(j, 1), W.shape[-3], SEED)
        X = features_at_depth(j, params, chain).detach().numpy()
        for i, (name, _, _) in enumerate(TARGETS):
            r2_train[i, j], r2_test[i, j] = lstsq_r2(X, y[name], TRAIN_FRAC)

    # report
    for tag, r2 in [("train", r2_train), ("test", r2_test)]:
        print(f"\nR^2 ({tag}):")
        header = f"{'target':<18}" + "".join(f"{d:>14}" for d in DEPTHS)
        print(header)
        for i, (name, _, _) in enumerate(TARGETS):
            row = f"{name:<18}" + "".join(f"{r2[i, j]:>14.3f}" for j in range(len(DEPTHS)))
            print(row)

    # heatmap (test R^2: the honest measure of mode selection)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    im = ax.imshow(r2_test, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(DEPTHS)), DEPTHS, rotation=20, ha="right")
    ax.set_yticks(range(len(TARGETS)), [t[0] for t in TARGETS])
    for i in range(len(TARGETS)):
        for j in range(len(DEPTHS)):
            ax.text(j, i, f"{r2_test[i, j]:.2f}", ha="center", va="center",
                    color="white" if r2_test[i, j] < 0.55 else "black", fontsize=11)
    ax.set_xlabel("L-CNN depth (one layer added at a time)")
    ax.set_ylabel("Wilson-loop target")
    ax.set_title("Linear read-out of gauge-invariant modes from L-CNN channels\n"
                 f"(2D SU({NC}), {L}x{L}, {B} hot-start configurations, random layer parameters)")
    fig.colorbar(im, ax=ax, label="test $R^2$")
    fig.tight_layout()

    out_pdf = Path(__file__).parent / "lcnn_mode_selection.pdf"
    out_png = Path(__file__).parent / "lcnn_mode_selection.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=200)
    print(f"\nfigure saved to {out_pdf}")
    print(f"figure saved to {out_png}")


if __name__ == "__main__":
    main()
