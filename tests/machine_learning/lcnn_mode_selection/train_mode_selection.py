"""
Trained mode selection of the Lattice Convolutional Neural Network (L-CNN)

Companion of `mode_selection.py` (the simple solid-base test): here the
layer parameters are trained by gradient descent, together with a linear
read-out, to fit the known Wilson loops. This is the "machine learned"
demonstration used for the talk figure.

https://arxiv.org/pdf/2012.12901
https://arxiv.org/pdf/2401.06481

Protocol
--------
1. Same ensemble, targets and layer chain as `mode_selection.py`
   (verified there: the 1x1 target matches the library plaquettes
   exactly). The whole chain runs in complex64 for speed; the R^2
   estimates are insensitive to this at the reported precision.
2. For each depth (one layer added at a time) and each target loop,
   the layer parameters and a linear read-out are trained by Adam on
   a subset of the configurations (80 train, 40 test out of the 200),
   with early stopping on the training loss.
3. The test R^2 is reported in a table and as a heatmap
   (`lcnn_mode_selection_trained.pdf`, `.png`).

Expected pattern
----------------
The plaquette is learnable at every depth (it is contained in the
input span; the trained convolution simply has to select it). The
rectangles cannot be produced by the convolution alone, which is
linear in the loop variables, but become learnable once the bilinear
products are available: the trained layers select the gauge-invariant
modes of the target loops.

Usage
-----
python train_mode_selection.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # parent of the repository: makes `import lattice_data_tools` work
from lattice_data_tools.links.configuration import GaugeConfiguration
from lattice_data_tools.links.parallel_transport import get_ParallelTransporters
from lattice_data_tools.machine_learning.lcnn import LCNN

from mode_selection import (
    B, L, D, NC, K, N_OUT, SEED,
    TARGETS, DEPTHS,
    target_values, features_at_depth, channel_features, lstsq_r2,
)

# ------------------------------ training parameters ------------------------

N_STEPS = 60      # Adam steps (upper bound; early stopping)
LR = 0.08         # Adam learning rate
N_TRAIN = 40      # training configurations (subset of the ensemble)
N_TEST = 20       # test configurations
PATIENCE = 30     # early stopping: steps without improvement

DEVICE = torch.device("cpu")
DTYPE = torch.complex64  # speed; R^2 insensitive at this precision

torch.set_num_threads(12)


# ------------------------------ training ------------------------------------


def trainable_params(depth_idx, n_in, seed):
    """
    Complex leaf tensors (requires_grad) for the layers up to the given
    depth, with a fixed seed.
    """
    torch.manual_seed(seed)
    params = {}
    if depth_idx >= 1:
        omega = (torch.rand(N_OUT, n_in, 2, 2 * K + 1) / (n_in * 2 * (2 * K + 1))).to(DTYPE)
        omega.requires_grad_(True)
        params["omega"] = omega
    if depth_idx >= 2:
        alpha = (torch.randn(N_OUT, N_OUT, N_OUT) / N_OUT ** 2).to(DTYPE)
        alpha.requires_grad_(True)
        params["alpha"] = alpha
    if depth_idx >= 4:
        beta = (torch.rand(2, N_OUT) / N_OUT).to(DTYPE)
        beta.requires_grad_(True)
        params["beta"] = beta
    return params


def train_depth_target(depth_idx, y, chain, seed, verbose=True):
    """
    Train the layer parameters and a linear read-out by Adam on the
    train subset; return the test R^2.
    """
    torch.manual_seed(seed)
    n = y.shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    train_idx, test_idx = perm[:N_TRAIN], perm[N_TRAIN:N_TRAIN + N_TEST]

    n_in = chain[2].shape[-3]
    params = trainable_params(depth_idx, n_in, seed)

    with torch.no_grad():
        n_feat = features_at_depth(depth_idx, params, chain).shape[-1]

    w = torch.zeros(n_feat, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, requires_grad=True)

    y_t = torch.tensor(y, dtype=torch.float32)
    y_mean, y_std = y_t[train_idx].mean(), y_t[train_idx].std()
    y_norm = (y_t - y_mean) / y_std

    opt = torch.optim.Adam(list(params.values()) + [w, b], lr=LR)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=50, gamma=0.5)

    t0 = time.time()
    best_loss, stale = np.inf, 0
    for step in range(N_STEPS):
        phi = features_at_depth(depth_idx, params, chain)  # (B, n_feat)
        mu, sd = phi[train_idx].mean(0), phi[train_idx].std(0) + 1e-9
        phi_n = (phi - mu) / sd
        y_pred = phi_n @ w + b
        loss = torch.mean((y_pred[train_idx] - y_norm[train_idx]) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        loss_val = loss.item()
        if loss_val < best_loss - 1e-4:
            best_loss, stale = loss_val, 0
        else:
            stale += 1
            if stale > PATIENCE:
                if verbose:
                    print(f"    early stop at step {step} "
                          f"({time.time() - t0:.0f} s)")
                break
        if verbose and step % 25 == 0:
            with torch.no_grad():
                preds = (phi_n[test_idx] @ w + b)
                ss_res = torch.sum((preds - y_norm[test_idx]) ** 2)
                ss_tot = torch.sum((y_norm[test_idx] - y_norm[test_idx].mean()) ** 2)
                r2_te = (1 - ss_res / ss_tot).item()
            print(f"    step {step:3d}: loss {loss_val:.4f}, "
                  f"test R^2 {r2_te:+.3f} ({time.time() - t0:.0f} s)")

    with torch.no_grad():
        phi = features_at_depth(depth_idx, params, chain)
        mu, sd = phi[train_idx].mean(0), phi[train_idx].std(0) + 1e-9
        phi_n = (phi - mu) / sd
        preds_test = (phi_n[test_idx] @ w + b)
        ss_res = torch.sum((preds_test - y_norm[test_idx]) ** 2)
        ss_tot = torch.sum((y_norm[test_idx] - y_norm[test_idx].mean()) ** 2)
        r2_te = (1 - ss_res / ss_tot).item()
    return r2_te


# ------------------------------ main -----------------------------------------

def main():
    print("=" * 60)
    print("L-CNN mode selection: trained layer parameters")
    print("=" * 60)

    torch.manual_seed(seed=SEED)

    t0 = time.time()
    U = GaugeConfiguration.from_hotstart(
        batchsize=B, L_mu=[L] * D, Nc=NC, seed=SEED,
        dtype=DTYPE, device=DEVICE, requires_grad=False,
    )
    print(f"ensemble: {B} configurations, {D}D lattice {L}x{L}, SU({NC}), "
          f"hot start, complex64 ({time.time() - t0:.1f} s)")

    # targets (conventions verified in mode_selection.py)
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

    # trained fits (depth 0: least-squares baseline, nothing to train)
    r2 = np.zeros((len(TARGETS), len(DEPTHS)))
    for i, (name, _, _) in enumerate(TARGETS):
        for j, depth in enumerate(DEPTHS):
            t1 = time.time()
            if j == 0:
                X = channel_features(W).numpy()
                _, r2[i, j] = lstsq_r2(X, y[name], 0.8)
            else:
                r2[i, j] = train_depth_target(j, y[name], chain, SEED + i * 10 + j)
            print(f"-> target {name:16s} depth {depth:14s}: "
                  f"test R^2 = {r2[i, j]:+.3f} ({time.time() - t1:.0f} s)")

    # report
    print("\ntest R^2 (trained layer parameters):")
    header = f"{'target':<18}" + "".join(f"{d:>14}" for d in DEPTHS)
    print(header)
    for i, (name, _, _) in enumerate(TARGETS):
        row = f"{name:<18}" + "".join(f"{r2[i, j]:>14.3f}" for j in range(len(DEPTHS)))
        print(row)

    # heatmap: the talk figure
    fig, ax = plt.subplots(figsize=(8, 4.2))
    im = ax.imshow(r2, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(DEPTHS)), DEPTHS, rotation=20, ha="right")
    ax.set_yticks(range(len(TARGETS)), [t[0] for t in TARGETS])
    for i in range(len(TARGETS)):
        for j in range(len(DEPTHS)):
            ax.text(j, i, f"{r2[i, j]:.2f}", ha="center", va="center",
                    color="white" if r2[i, j] < 0.55 else "black", fontsize=11)
    ax.set_xlabel("L-CNN depth (one layer added at a time)")
    ax.set_ylabel("Wilson-loop target")
    ax.set_title("Gauge-invariant modes machine learned by the L-CNN\n"
                 f"(2D SU({NC}), {L}x{L}, {B} hot-start configurations, trained layer parameters)")
    fig.colorbar(im, ax=ax, label="test $R^2$")
    fig.tight_layout()

    out_pdf = Path(__file__).parent / "lcnn_mode_selection_trained.pdf"
    out_png = Path(__file__).parent / "lcnn_mode_selection_trained.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=200)
    print(f"\nfigure saved to {out_pdf}")
    print(f"figure saved to {out_png}")


if __name__ == "__main__":
    main()
