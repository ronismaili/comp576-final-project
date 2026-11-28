---
title: Activation Functions
type: concept
sources: [lec03-neural-networks-and-backprop, lec05-intro-to-convnets, nn-as-splines, lec08-gated-rnns]
tags: [activation, relu, training]
updated: 2026-10-19
---

# Activation Functions

The elementwise nonlinearity $f$ in $a=f(Wx+b)$. Without it, depth adds nothing ([[neural-network-basics]]). The choice affects gradient flow, initialization, and what kind of functions the network naturally represents.

| Function | Formula *(background)* | Notes from the lectures |
|---|---|---|
| Sigmoid | $\sigma(x)=1/(1+e^{-x})$ | Saturates, so gradients vanish; not zero-centred |
| Tanh | $\tanh(x)$ | Zero-centred but still saturates |
| **ReLU** | $\max(0,x)$ | Fast, no saturation for $x>0$; can be **"dead" in the negative region** |
| Leaky ReLU | $\max(\alpha x,x)$ | Fixes dead units |
| ELU | $x$ if $x>0$, else $\alpha(e^x-1)$ | Smooth, mean closer to zero |
| Maxout | $\max(w_1^\top x+b_1,\,w_2^\top x+b_2)$ | Generalizes ReLU; doubles the parameters |

**In practice** *(the slide is image-only; the CS231n advice is background)*: use ReLU and watch the learning rate; try Leaky ReLU, ELU or Maxout; avoid sigmoid.

## Interaction with initialization
Xavier init assumes linear or zero-mean activations, which ReLU breaks. He init (variance $2/n_{in}$) compensates. See [[weight-initialization]].

## Function-space view
- A ReLU net is a **continuous piecewise-linear spline**, and each unit adds one breakpoint ([[neural-nets-as-splines]]).
- Other activations give other basis functions: a step gives piecewise constant, ReLU² gives piecewise quadratic, and saturating ReLU gives a saturating basis. The activation therefore sets the network's [[implicit-regularization|implicit bias]].
- RNN stability analyses use **Taylor expansions** of activations to see how variance propagates (Xu, Huang, Li; [[recurrent-neural-networks]]).

## Related
[[weight-initialization]] · [[neural-network-basics]] · [[neural-nets-as-splines]] · [[lstm-and-gru]] (sigmoid gates, tanh state)

## Sources
[[lec03-neural-networks-and-backprop]] · [[lec05-intro-to-convnets]] · [[nn-as-splines]] · [[lec08-gated-rnns]]
