---
title: Neural Network Basics (Feedforward Nets / MLPs)
type: concept
sources: [lec01-intro-deep-learning, lec03-neural-networks-and-backprop]
tags: [mlp, feedforward, notation]
updated: 2026-10-19
---

# Neural Network Basics

A feedforward neural network maps inputs to outputs through layers that alternate **linear (affine) maps** and **elementwise nonlinearities**. It is very expressive and only loosely inspired by the brain. The course follows UFLDL notation.

## Terminology
- **Units:** input, hidden and output.
- **Net input (pre-activation):** $z^{(l+1)} = W^{(l)} a^{(l)} + b^{(l)}$
- **Activation:** $a^{(l+1)} = f(z^{(l+1)})$, with $a^{(1)}=x$. See [[activation-functions]].
- **Feedforward propagation:** apply these two equations layer by layer, in scalar, vector or deep-vector form.
- **Training objective** *(UFLDL form, background)*:
$$J(W,b)=\frac1m\sum_{i=1}^m \tfrac12\lVert h_{W,b}(x^{(i)})-y^{(i)}\rVert^2+\frac\lambda2\sum_l\lVert W^{(l)}\rVert_F^2$$
  Minimize it with [[gradient-descent-and-optimizers|gradient descent]], computing gradients by [[backpropagation]].

## Why depth and nonlinearity?
- Composing **linear** functions stays linear: $a(ax+b)+b$ is still affine.
- Composing **nonlinear** functions grows complexity quickly: iterating $x^2$ gives $x^{2^k}$. Exercise from Lec 3, after Bengio.
- So depth with nonlinearity can, in principle, represent far more complex functions with the same number of units. Whether those functions are *learnable* is a separate question. See [[universal-approximation]] and [[neural-nets-as-splines]] (depth helps learnability more than expressivity).

## Related
[[early-neuron-models]] · [[activation-functions]] · [[backpropagation]] · [[universal-approximation]] · [[convolutional-layer]] · [[recurrent-neural-networks]]

## Sources
[[lec01-intro-deep-learning]] · [[lec03-neural-networks-and-backprop]]
