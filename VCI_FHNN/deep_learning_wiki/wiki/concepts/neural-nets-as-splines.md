---
title: Neural Nets as Splines (Function-Space View)
type: concept
sources: [nn-as-splines, lec01-intro-deep-learning, lec02-history-of-neural-networks]
tags: [theory, splines, relu, loss-surface, depth, neuroscience]
updated: 2026-10-19
---

# Neural Nets as Splines

Ankit Patel's lab studies networks in **function space** instead of weight space. A ReLU network computes a **continuous piecewise-linear (CPWL) spline**, so it can be reparameterized by the spline's own parameters. This explains several otherwise puzzling phenomena: overparameterization, the lottery ticket hypothesis, benign non-convex loss surfaces, and [[implicit-regularization]].

## Why function space?
- Weight space → function is **many-to-one**: there is a big symmetry ("gauge") group (e.g. rescaling or permuting neurons), so many degrees of freedom are "unfunctional".
- Spline parameters (**breakpoints, curvatures, orientations**) don't have this redundancy: **every degree of freedom affects the function and the loss**.

## The BDSO reparameterization (shallow univariate ReLU net)
$$f(x)=\sum_{i=1}^H v_i\,\mathrm{ReLU}(w_ix+b_i)+c$$
Each neuron $i$ contributes:
- a **breakpoint** $\beta_i=-b_i/w_i$, where its slope changes;
- a **delta-slope** ("curvature") $\mu_i=v_i|w_i|$, the size of the slope change;
- an **orientation** $s_i=\operatorname{sign}(w_i)$, facing right or left.

Breakpoints plus delta-slopes let the network model curvature. **Each breakpoint only "sees" the data and residuals on the side it faces.**

**Generalization:** multivariate inputs and arbitrary activations give a **continuous basis expansion**, $f(x)=\int c(\theta)\,\phi(x;\theta)\,d\theta$. Each neuron is coefficient × basis function, and the activation sets the basis (ReLU, step, saturating ReLU, PowerReLU). This is related to a **dual Radon transform**, so the tools of function space and basis expansions apply to NN problems.

## Main findings
**Initialization.** See [[weight-initialization]].
- Random inits give correlated breakpoints and delta-slopes, and depth pushes delta-slopes toward 0.
- If breakpoints don't match where the target curves, GD optimizes badly. A data-dependent breakpoint init fixes it.

**Loss surface.**
- Overparameterization produces "lonely partitions" (each data region gets its own breakpoint), which gives **global minima**.
- The Hessian is a **Gram matrix**, so it is PSD. It is PD iff the generating vectors are linearly independent. If two neurons share an activation pattern, there is a zero eigenvalue, i.e. a flat valley.
- Critical points come in **6 types**: 1 local-minimum type and 5 degenerate types.

**Gradient descent.**
- GD is **suboptimal** compared with globally optimal piecewise-linear regression.
- "Global moves" that relocate bad breakpoints during training rescue it.
- Dynamical laws for breakpoints, curvatures and the function are derived. They relate to the **Neural Tangent Kernel** (NTK).

**Depth: expressivity or learnability?**
- Depth adds little expressivity (consistent with Hanin & Rolnick 2019).
- Depth gives **breakpoint mobility**: faster breakpoint movement, birth and death.
- In deeper nets breakpoints are **more attracted to curvature**: correlation with target curvature is 0.32 for 1 layer vs. 0.49 for 4 layers.
- This revisits Lec 2's "expressibility ≠ learnability" ([[universal-approximation]]).

**Generalization.** See [[implicit-regularization]].

**GANs.** Implicit regularization makes discontinuities hard to fit, which leads to mode collapse. Fixes are discussed in [[generative-adversarial-networks]].

**Adversarial examples.** "Implicit Fourier regularization" may explain high-frequency, low-amplitude adversarial attacks.

## Implications for neuroscience
- **Inference:** each neuron is a basis function, and each **cell type is a type of basis function**. A population is an **overcomplete basis**, so distributed codes with mixed selectivity are normal and efficient. Implicit regularization decides how distributed or concentrated the code is. Saturating responses change the representation a lot.
- **Learning:** implicit regularization should happen for *any* gradual learning rule. Initialization matters a great deal, so evolution may select implicit biases and store them in the genome through cell types and plasticity rules. E/I balance should shape the representation.
- **Neuron–neuron correlations are a feature, not a bug.** They may signal implicit regularization rather than something that needs decorrelating.

## Future work (2020)
Deeper FFNNs, RNNs and GANs; high dimensions; fast visualization tools; inductive biases of neurally consistent models (conductance-weighted averaging, Dale's law).

## Related
[[implicit-regularization]] · [[universal-approximation]] · [[activation-functions]] · [[weight-initialization]] · [[gradient-descent-and-optimizers]] · [[generative-adversarial-networks]]

## Sources
[[nn-as-splines]] · [[lec01-intro-deep-learning]] · [[lec02-history-of-neural-networks]]
