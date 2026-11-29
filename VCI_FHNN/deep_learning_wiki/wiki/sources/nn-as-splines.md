---
title: "Guest Lecture: Understanding Neural Nets as Splines"
type: source
raw: raw/2020-ELEC_COMP-576_NNasSpine.pdf
lecturer: Ankit B. Patel (Patel Lab; with Fabio Anselmi)
date: 2020-11-04
tags: [theory, splines, implicit-regularization, loss-surface, ntk, neuroscience]
updated: 2026-10-19
---

# Understanding Neural Nets as Splines: Theory, Experiment, and Applications to Neuroscience

**Speaker:** Ankit B. Patel (joint work with J. Sahs, R. Pyle, A. Damaraju, J. Caro, A. Lu; slide also lists Fabio Anselmi) · **Date:** Nov 4, 2020 · **Raw:** `raw/2020-ELEC_COMP-576_NNasSpine.pdf` → `raw/md/2020-ELEC_COMP-576_NNasSpine.md`

## Summary

A research talk that tries to explain puzzling deep-learning phenomena by moving from **weight space** to **function space**. A univariate ReLU net is a continuous piecewise-linear (CPWL) spline. Reparameterizing weights and biases into **breakpoints, delta-slopes (curvatures) and orientations** removes the many-to-one symmetry ("gauge") of weight space. In those coordinates you can analyse initialization, the loss surface, gradient-descent dynamics, the role of depth, and **implicit regularization**. The talk then draws implications for neuroscience.

## Key points

- **Unexplained phenomena:** overparameterization is needed for *training* rather than expressivity; the lottery ticket hypothesis; a non-convex loss with many near-global minima; implicit regularization despite an underdetermined problem.
- **Related work:** Du/Arora (prediction dynamics), Neyshabur/Srebro (implicit regularization, low-norm solutions), Baraniuk (spline view), NTK (Jacot 2018), double descent (Belkin 2019), Williams et al. 2019.
- **[[neural-nets-as-splines|Reparameterization]]:** each ReLU neuron contributes one breakpoint with a delta-slope, and it only "sees" data on the side it faces. Multivariate inputs and general activations become a continuous basis expansion, related to a dual Radon transform.
- **Initialization:** standard random inits put breakpoints and delta-slopes in a correlated way; depth pushes delta-slopes toward 0. If breakpoints don't match the target's curvature, GD struggles. A data-dependent breakpoint init fixes this.
- **Loss surface:** overparameterization leads to "lonely partitions", which lead to global minima. The Hessian is a Gram matrix (PSD) with zero eigenvalues when two neurons share an activation pattern. Critical points fall into 6 types: 1 local-minimum type and 5 degenerate types.
- **GD is suboptimal** compared with globally optimal PWL regression. Relocating "bad" breakpoints during training helps.
- **[[implicit-regularization]]:**
  - Wider nets give smoother fits, and spiky initializations are *remembered* through training.
  - In the **kernel regime**, a flat init + GD + ReLU parameterization provably yields a **cubic spline** fit.
  - In the **rich regime**, the init weight scale sets the relative learning rate of breakpoints vs. delta-slopes, which gives less smoothness and more concentrated curvature.
- **Depth** adds little expressivity (consistent with Hanin & Rolnick 2019) but helps **learnability**: breakpoints move faster, are born and die, and are more attracted to curvature. Correlation with target curvature is 0.32 for a shallow net vs. 0.49 for a 4-layer net.
- **GANs:** implicit regularization makes it hard to fit discontinuities, which causes mode collapse. Deeper discriminators help. Minimax (Follow-the-Ridge) + preconditioning gives adaptive regularization and better mode coverage.
- **Neuroscience implications:**
  - Each neuron is a basis function and each cell type a basis family.
  - Mixed selectivity and distributed codes are normal.
  - Initialization and implicit bias may be selected by evolution and stored in cell types.
  - Neuron-neuron correlations are a feature, not a bug.
- Implicit Fourier regularization may explain high-frequency, low-amplitude adversarial attacks.

## Concepts touched

[[neural-nets-as-splines]] · [[implicit-regularization]] · [[universal-approximation]] · [[weight-initialization]] · [[generative-adversarial-networks]] · [[activation-functions]]
