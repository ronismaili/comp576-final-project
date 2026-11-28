---
title: Weight Initialization
type: concept
sources: [lec05-intro-to-convnets, nn-as-splines]
tags: [initialization, training]
updated: 2026-10-19
---

# Weight Initialization

Initialization decides whether signals and gradients survive a deep network. A bad init makes activations collapse or explode. The function-space view adds that **the init is "remembered" through training** and shapes the final solution.

## Lessons from Lec 5
- **All zeros:** every unit computes the same thing and the gradients in the backward pass become zero, so symmetry is never broken.
- **Small random**, `W = 0.01 * np.random.randn(D, H)`: fine for small nets. In a 10-layer, 500-unit tanh net the activations shrink toward zero layer by layer, so the gradients vanish too.
- **Xavier / Glorot (2010)**, `W = np.random.randn(D, H) / np.sqrt(fan_in)`:
  - Derived for linear activations: $\mathrm{Var}(s)=\mathrm{Var}(x)$ requires $\mathrm{Var}(w)=1/n$.
  - It assumes zero-mean inputs, which **breaks with ReLU**.
- **He et al. (2015):** for ReLU, use $\mathrm{Var}(w)=2/\text{fan\_in}$.
- **Further reading:** Saxe 2013 (exact dynamics of deep linear nets), Sussillo & Abbott 2014 (random walk init), Krähenbühl 2015 (data-dependent init), Mishkin & Matas 2015 ("All you need is a good init").

## Function-space view ([[neural-nets-as-splines]])
- Standard random inits produce a specific joint density of **breakpoints** and **delta-slopes**, with a non-obvious correlation between breakpoint location and curvature.
- **Depth pushes delta-slopes toward zero:** standard inits are very **flat** functions.
- A mismatch between where the breakpoints are and where the target function curves leads to poor GD. A **data-dependent breakpoint init** fixes this.
- **Spiky inits are remembered** through training and raise generalization error. Flat inits plus GD give smooth (cubic spline) fits. See [[implicit-regularization]].
- The init weight scale moves training between the **kernel regime** and the **rich regime**.

## Related
[[activation-functions]] · [[normalization]] · [[gradient-descent-and-optimizers]] · [[implicit-regularization]] · [[recurrent-neural-networks]]

## Sources
[[lec05-intro-to-convnets]] · [[nn-as-splines]]
