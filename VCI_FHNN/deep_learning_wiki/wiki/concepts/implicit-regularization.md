---
title: Implicit Regularization
type: concept
sources: [nn-as-splines, lec01-intro-deep-learning]
tags: [theory, generalization, overparameterization, kernel-regime]
updated: 2026-10-19
---

# Implicit Regularization

Overparameterized networks can fit the training data in infinitely many ways (an underdetermined problem), yet **gradient descent picks solutions that generalize** without any explicit regularizer. The bias comes from the **parameterization, the initialization and the optimizer**. This page explains it in the function-space view of [[neural-nets-as-splines]].

## Background (related work)
- Neyshabur, Srebro et al. (2015–): implicit bias toward **low weight-norm** solutions; an ICLR 2020 paper characterizes low-norm ReLU nets.
- **NTK** (Jacot et al. 2018): in the massively overparameterized limit, training reduces to **linear (kernel) dynamics**.
- **Double descent** (Belkin et al. 2019): the U-shaped bias–variance curve is replaced by a second descent beyond the interpolation threshold.
- Williams et al. (2019): similar results for shallow univariate ReLU nets.

## Experimental facts (Patel lab)
- **Width:** wider nets (20 → 40 → 200 units) give smoother interpolants, whether the target is two lines, a smooth function or a sharp one.
- **Init smoothness:** **spiky inits are remembered** through training and significantly raise generalization error. Going deeper can lower the error but doesn't always help.
- Final roughness is proportional to init roughness and shrinks with width. Roughness is measured as $\int f''(x)^2dx$, i.e. via delta-slopes *(measure partly background)*.

## Theory
1. **Standard random inits are very flat.** With width 200, smoothness is concentrated near zero, so delta-slopes are near 0 with high probability.
2. **Kernel regime:** flat init + GD + ReLU parameterization gives a **cubic spline**.
   - Neurons inside a data gap all see very similar gradients.
   - Take the continuum limit (overparameterization) with a flat initial curvature (essential for smoothness), then integrate twice in $x$.
   - The result is a **piecewise cubic spline**: 0th-order conditions from the loss, 1st-order (slope continuity) from the parameterization.
   - Simulations at widths 40 and 100 match the predicted spline.
3. **Rich regime** (larger init scale $\alpha$):
   - The init weight scale controls the relative learning rate of breakpoints vs. delta-slopes.
   - This gives **less smoothness** and **more concentration of curvature** in a few breakpoints.
   - The piecewise-quadratic loss surface has 3 types of critical points, matching 3 types of breakpoint attractors.

## Consequences
- **Generalization** without explicit regularizers ([[regularization]]).
- **GAN mode collapse:** smooth implicit bias resists the discontinuities needed to separate modes ([[generative-adversarial-networks]]). Preconditioning makes the bias adaptive.
- **Adversarial vulnerability:** implicit *Fourier* regularization is linked to high-frequency, low-amplitude attacks.
- **Neuroscience:** any gradual learning rule should show implicit regularization, so innate initial biases (cell types) matter.

## Related
[[neural-nets-as-splines]] · [[weight-initialization]] · [[regularization]] · [[universal-approximation]] · [[gradient-descent-and-optimizers]]

## Sources
[[nn-as-splines]] · [[lec01-intro-deep-learning]]
