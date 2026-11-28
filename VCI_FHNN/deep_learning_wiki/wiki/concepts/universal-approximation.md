---
title: Universal Approximation & Expressivity vs. Learnability
type: concept
sources: [lec02-history-of-neural-networks, lec03-neural-networks-and-backprop, nn-as-splines]
tags: [theory, expressivity]
updated: 2026-10-19
---

# Universal Approximation & Expressivity vs. Learnability

A one-hidden-layer network can approximate any continuous function on a compact set arbitrarily well. A recurring theme of the course is that this says **nothing about whether gradient descent will find those parameters**.

## The theorem
- **Cybenko (1989):** proved it for sigmoid activations.
- **Hornik (1991):** showed that the power comes from the **multilayer feedforward architecture itself**, not from the specific activation.
- Statement *(background)*: for any continuous $f$ on compact $K\subset\mathbb R^n$ and any $\varepsilon>0$, there exist $N$, $v_i$, $w_i$, $b_i$ such that $\left|\sum_{i=1}^N v_i\,\sigma(w_i^\top x+b_i)-f(x)\right|<\varepsilon$ on $K$.
- **Intuition** (asked in Lec 3): pairs of steep sigmoids make "bumps", and a sum of bumps approximates any function, much like a Riemann sum *(background)*. With ReLUs, each unit adds a breakpoint to a piecewise-linear spline. See [[neural-nets-as-splines]].

## Precursors
- McCulloch–Pitts nets can express any Boolean function. See [[early-neuron-models]].
- Perceptrons are limited to linearly separable functions (XOR).

## Expressibility ≠ learnability
- Lec 2 slide: a function can be "easy to express but difficult to learn/optimize (not enough breakpoints nearby and not able to move them)".
- The NN-as-splines talk adds:
  - Depth adds little expressivity (Hanin & Rolnick 2019) but improves **breakpoint mobility**, which makes functions learnable.
  - Overparameterization helps *training*, not expressivity.

## Related
[[neural-network-basics]] · [[early-neuron-models]] · [[neural-nets-as-splines]] · [[implicit-regularization]]

## Sources
[[lec02-history-of-neural-networks]] · [[lec03-neural-networks-and-backprop]] · [[nn-as-splines]]
