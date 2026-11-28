---
title: Normalization (BatchNorm, LayerNorm, Streamlined Normalization)
type: concept
sources: [lec05-intro-to-convnets, lec07-1-visualizing-convnets-and-rnns, lec08-gated-rnns, lec07-intro-to-transformers]
tags: [normalization, batchnorm, layernorm, training-stability]
updated: 2026-10-19
---

# Normalization

Normalization layers re-centre and re-scale activations so their statistics stay stable through depth (or time). This makes training faster and less sensitive to [[weight-initialization]] and the learning rate.

## Batch normalization (Ioffe & Szegedy 2015 *(background)*)
For each feature, normalize over the **mini-batch**, then apply a learned affine map:
$$\hat x = \frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\qquad y=\gamma\hat x+\beta$$
- At test time, use running averages of $\mu$ and $\sigma^2$.
- Usually placed after the conv/FC layer and before the nonlinearity.
- It allows higher learning rates and has a mild regularizing effect.
- Lec 5 also links an OpenReview discussion (rkxQ-nA9FX) on *why* BN works. Its mechanism is still debated *(background)*.

## Layer normalization (Ba, Kiros, Hinton 2016)
- Normalizes over the **features of a single example** rather than over the batch, so it doesn't depend on batch size.
- Introduced to **stabilize RNN hidden-state dynamics** ([[recurrent-neural-networks]]).
- It became the standard normalization in **Transformers**, used inside every residual block ([[attention-and-transformers]]).

## Streamlining normalization (Liao, Kawaguchi, Poggio)
Presented in [[lec08-gated-rnns]]. It unifies normalization variants and applies them to RNNs, with a comparison table of normalization techniques.

## Why RNNs and deep nets need it
The variance of activations and gradients **grows multiplicatively** with depth or time (Xu, Huang, Li). The aim is to keep it near 1 per layer, which is the same goal as variance-preserving init.

## Related
[[weight-initialization]] · [[recurrent-neural-networks]] · [[attention-and-transformers]] · [[regularization]] · [[cnn-architectures]]

## Sources
[[lec05-intro-to-convnets]] · [[lec07-1-visualizing-convnets-and-rnns]] · [[lec08-gated-rnns]] · [[lec07-intro-to-transformers]]
