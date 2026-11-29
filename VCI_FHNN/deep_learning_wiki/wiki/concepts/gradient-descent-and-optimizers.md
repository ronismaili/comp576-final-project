---
title: Gradient Descent & Optimizers
type: concept
sources: [lec03-neural-networks-and-backprop, lec05-intro-to-convnets]
tags: [optimization, sgd, adam]
updated: 2026-10-19
---

# Gradient Descent & Optimizers

Neural nets are trained by iteratively stepping parameters against the gradient of the loss. The gradient comes from [[backpropagation]]. Plain GD has two problems: **no guarantee of a global optimum**, and a **learning rate that must be tuned carefully**. Modern variants add stochasticity, momentum and per-parameter adaptive step sizes.

## Variants (Lec 5)

| Method | Update idea *(formulas are background)* |
|---|---|
| Batch GD | $\theta \leftarrow \theta-\eta\nabla J(\theta)$ on the full dataset |
| Stochastic GD | gradient from one example: noisy but cheap |
| **Mini-batch SGD** | gradient from a batch of size $B$; the standard choice |
| Momentum | $v\leftarrow\mu v-\eta g$; $\theta\leftarrow\theta+v$ (a "ball rolling" with velocity) |
| Nesterov momentum | evaluate the gradient at the look-ahead point $\theta+\mu v$ |
| Adagrad | divide by $\sqrt{\sum g^2}$: "higher grads → lower lr" |
| RMSProp | divide by a **moving average** of squared gradients |
| **Adam** | RMSProp + momentum (with bias correction); "most recommended" |

## In practice
- **Adam is the default** in most cases.
- SGD with (Nesterov) momentum is more standard than second-order methods because it is simpler and scales better.
- If full-batch updates are affordable, try **L-BFGS**, and turn off all sources of noise.
- **Anneal the learning rate:** step decay, exponential decay or $1/t$ decay *(background)*.
- Demo comparing optimizers: cs231n.github.io/neural-networks-3/#sgd

## Related
[[backpropagation]] · [[weight-initialization]] · [[normalization]] · [[training-practice]] · [[neural-nets-as-splines]] (GD vs. globally optimal fits)

## Sources
[[lec03-neural-networks-and-backprop]] · [[lec05-intro-to-convnets]]
