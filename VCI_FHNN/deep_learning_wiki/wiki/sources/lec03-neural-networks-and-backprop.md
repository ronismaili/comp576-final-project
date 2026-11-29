---
title: "Lecture 3: Neural Networks & Backpropagation"
type: source
raw: raw/Lec-03_f20.pdf
lecturer: Ankit B. Patel
tags: [mlp, backprop, autodiff, universal-approximation, gradient-descent]
updated: 2026-10-19
---

# Lecture 3: Neural Networks & Backpropagation

**Lecturer:** Ankit B. Patel · **Term:** Fall 2020 · **Raw:** `raw/Lec-03_f20.pdf` (duplicate: `Lec-03_f20 (1).pdf`) → `raw/md/Lec-03_f20.md`

## Summary

This lecture covers the formal core of feedforward nets: definitions and notation (UFLDL style), why composing nonlinearities adds expressive power, the classic expressivity theorems (McCulloch–Pitts, Rosenblatt, Cybenko/Hornik), gradient descent, and the backpropagation algorithm treated as **reverse-mode automatic differentiation**, including its complexity guarantees. It closes with an intro to convnets.

## Key points

- **Definitions:** input/hidden/output units, net input, activation, and feedforward propagation in scalar, vector and deep vector form, plus the training objective. See [[neural-network-basics]].
- **Composition gives expressivity** (Bengio's argument). Exercise: iterate $f(x)=x^2$ versus $f(x)=ax+b$. Composing linear maps stays linear, while composing nonlinear maps grows complexity quickly.
- **Perceptron limits:** Rosenblatt's over-enthusiastic convergence claim, then Minsky & Papert (1969) showing it only solves linearly separable problems (not XOR or NXOR). See [[early-neuron-models]].
- **[[universal-approximation|Universal approximation theorem]]:** Cybenko (1989, sigmoid) and Hornik (1991, the architecture rather than the specific activation). It says nothing about learnability.
- **[[gradient-descent-and-optimizers|Gradient descent]] problems:** the global optimum is not guaranteed, and the learning rate must be chosen carefully.
- **[[backpropagation]] = reverse-mode AD:**
  - For a scalar loss, all gradients cost about one forward pass (the **cheap gradient principle**). Memory scales with forward-pass operations.
  - There is no cheap Jacobian or Hessian principle, but Jacobian-vector and Hessian-vector products are cheap ($O(n)$).
  - It is not symbolic differentiation (which suffers *expression swell*) and not finite differences (cost of 2 forward passes per input, plus precision issues).
  - It stores numeric values, not expressions.
- **Worked examples:** CMU 10-601 backprop example and the CS231n computational-graph example.
- **Question posed:** what goes wrong with deeply nested functions? (Answer: vanishing/exploding gradients; see [[recurrent-neural-networks]] and [[weight-initialization]].)
- **Demo:** ConvNetJS 2-D classification playground.

## Concepts touched

[[neural-network-basics]] · [[early-neuron-models]] · [[universal-approximation]] · [[gradient-descent-and-optimizers]] · [[backpropagation]] · [[convolutional-layer]]
