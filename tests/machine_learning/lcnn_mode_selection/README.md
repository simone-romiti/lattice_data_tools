# L-CNN mode selection

Minimal tests of features of the L-CNN implementation
([arXiv:2012.12901](https://arxiv.org/abs/2012.12901),
[arXiv:2401.06481](https://arxiv.org/abs/2401.06481)):
do the channel outputs of each layer contain the gauge-invariant
modes of the known Wilson loops? Everything runs in seconds on CPU.

## Contents

- `mode_selection.py` — the simple solid-base test (least-squares
  read-out, random layer parameters).
- `train_mode_selection.py` — the trained version (Adam on the layer
  parameters and the read-out), kept minimal for quick reproduction.

Both use the same minimal ensemble and targets:

- 100 independent hot-start configurations of a 2D SU(3) lattice (6x6)
- target loops: plaquette 1x1 and rectangles 2x1, 2x2 as lattice
  averages of Re Tr
- layer chain, one layer added at a time: input W[U], +L-Conv,
  +L-Bilin, +L-Act, +L-Exp

## What the simple test verifies

- The 1x1 loop construction matches `WilsonLoopsGenerator.plaquettes`
  exactly (asserted in the script): the target conventions are
  verified.
- The plaquette mode is contained in the span of the input channels
  and is linearly readable at depths 0, 1 and 4 (test R^2 = 1.000).
- At depths 2 and 3 the bilinear mixing partially consumes the
  plaquette channel (test R^2 drops): the L-Bilin products replace
  the channels rather than adding to them. A feature to be aware of
  when stacking layers.
- With random layer parameters, the rectangle modes are NOT contained
  in the span of the channels (test R^2 ~ 0): random mixing does not
  automatically select the gauge-invariant modes one wants.

## What the trained test shows

- The plaquette is learnable at depths 0 to 3 (test R^2 ~ 1), also
  with few samples: the trained convolution simply has to select it.
- The rectangles are NOT learned at this minimal scale: the training
  loss goes to zero (the network fits the training configurations
  almost perfectly) but the test R^2 stays negative. This is
  overfitting in the small-data regime, compounded by the weakness of
  the rectangle signal (even hand-built products of adjacent
  plaquettes correlate with the rectangle targets at only ~0.1).
- Consequence for the talk figure: the heatmap "gauge-invariant modes
  machine learned by the L-CNN" cannot be produced by this minimal
  protocol. Making the rectangles learnable requires a scaled-up
  protocol (many more configurations, or per-site fitting), which is
  beyond the scope of these minimal tests.

## Usage

```bash
python mode_selection.py        # seconds
python train_mode_selection.py  # seconds
```

Requirements: `torch`, `numpy`, `matplotlib`. The layer einsums need
the complex dtype of the configuration: the parameter generators of
the `LCNN` class return real arrays and are cast in the scripts.
