---
title: Backpropagation (Reverse-Mode Automatic Differentiation)
type: concept
sources: [lec02-history-of-neural-networks, lec03-neural-networks-and-backprop, lec07-1-visualizing-convnets-and-rnns]
tags: [backprop, autodiff, optimization, history]
updated: 2026-10-19
---

# Backpropagation

Backpropagation computes the gradient of a scalar loss with respect to all parameters by applying the **chain rule** systematically, from the output back to the inputs. It is **reverse-mode automatic differentiation**. Its key property is the **cheap gradient principle**: all gradients cost about the same as one forward pass.

## How it works
1. **Forward pass:** compute and *store* each intermediate value.
2. **Backward pass:** start from $\partial J/\partial J=1$. At each node, multiply the incoming gradient by the local derivative (chain rule) and pass it to the node's inputs. Sum where paths merge.
3. Backprop stores **numeric values** of derivatives, not their symbolic expressions.

For a layered net *(background, UFLDL form)*:
$$\delta^{(L)} = \nabla_a J \odot f'(z^{(L)}),\qquad \delta^{(l)} = \big(W^{(l)\top}\delta^{(l+1)}\big)\odot f'(z^{(l)}),\qquad \nabla_{W^{(l)}}J=\delta^{(l+1)}a^{(l)\top}$$

## Complexity (Griewank; Baydin et al. 2015)

| Method | Cost for gradient of a scalar output w.r.t. $n$ inputs | Notes |
|---|---|---|
| **Reverse-mode AD (backprop)** | about 1 forward pass (constant factor) | Memory scales with the number of forward operations |
| Forward-mode AD | about $n$ forward passes | Good when there are few inputs and many outputs |
| Finite differences | 2 forward passes per input (centred) | Slow in high dimensions, precision issues, needs a step size |
| Symbolic differentiation | can blow up | **Expression swell** unless common subexpressions are reused |

- There is **no cheap Jacobian or Hessian principle**. But a Jacobian-vector product costs about the same as a gradient, and a Hessian-vector product is $O(n)$ instead of $O(n^2)$.
- An explicit formula for the output isn't needed, only an algorithm that computes it.

## History (1960–86)
Kelley (1960) and Bryson (1961), dynamic programming in control theory → Stuart Dreyfus, chain-rule derivation (1962) → Linnainmaa, general AD (1970) → Dreyfus, controller parameters (1973) → **Werbos** brings it to NNs (1974) → **Rumelhart, Hinton & Williams** (1986) learn hidden-layer representations.

(The slides credit the 1962 derivation to "Stephen Dreyfus". Historically it was Stuart Dreyfus *(background)*.)

## Problems with deep nesting
Gradients are products of many local Jacobians, so they can **vanish or explode**. That motivates [[weight-initialization]], [[normalization]], residual connections ([[cnn-architectures]]), gradient clipping and gated units ([[lstm-and-gru]]). In RNNs, backprop applied over time is **BPTT** ([[recurrent-neural-networks]]).

## Related
[[gradient-descent-and-optimizers]] · [[neural-network-basics]] · [[recurrent-neural-networks]] · [[weight-initialization]]

## Sources
[[lec02-history-of-neural-networks]] · [[lec03-neural-networks-and-backprop]] · [[lec07-1-visualizing-convnets-and-rnns]]
