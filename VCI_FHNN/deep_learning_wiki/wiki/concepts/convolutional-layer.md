---
title: Convolutional Layer & Pooling
type: concept
sources: [lec05-intro-to-convnets, lec02-history-of-neural-networks, lec03-neural-networks-and-backprop, lec06-species-of-convnets]
tags: [cnn, convolution, pooling]
updated: 2026-11-11
---

# Convolutional Layer & Pooling

The core building block of convnets. A small learned filter slides over the input and computes a dot product at each location, giving a feature map. A stack of filters gives a stack of maps. Pooling then summarizes neighbourhoods.

## Mechanics *(CS231n figures; numbers are background)*
- Input $W\times H\times C$, with $K$ filters of size $F\times F\times C$, stride $S$ and zero-padding $P$. The output is $W' \times H'\times K$ with
$$W'=\frac{W-F+2P}{S}+1$$
- It is **common to zero-pad the border** to preserve spatial size.
- **Neural view:** each output is a neuron with a local receptive field, and all neurons in a map **share weights**.
- **1×1 convolutions** mix channels at each location, $Y_{j,k}=\sum_i X(j,k,i)\,K(1,1,i)$, for cheap dimension reduction (GoogLeNet; [[cnn-architectures]]).
- **Dilated** and **causal** convolutions: see [[wavenet-and-dilated-convolution]].

## Why convolution (Lec 5)
1. **Local connectivity:** structured high-dimensional signals such as images are *locally correlated*.
2. **Parameter sharing:** the same filter everywhere uses far fewer parameters than a dense MLP.
3. **Translation equivariance:** shifting the input shifts the activation map by the same amount.

*Question posed:* what is the structure of the matrix for a convolution? It is (doubly block) **Toeplitz**, or circulant with periodic padding. Circulant matrices are diagonalized by the DFT, which gives **FFT-based convolution** *(answer is background)*.

## Pooling
- **Spatial max-pooling** takes the max over each window (often 2×2, stride 2). It downsamples and adds **local invariance**: shifting the input by one pixel left about 50% of the pooled outputs unchanged (Goodfellow et al. 2016).
- In the brain analogy, convolution is the **S-cell / AND / template matching** step and pooling is the **C-cell / OR / robustness to nuisances** step. See [[nuisance-variation-and-disentangling]].

## Lineage
Hubel & Wiesel (1962) → Fukushima's Neocognitron (1979/80: conv layers, weight replication, WTA subsampling; unsupervised) → LeCun (1989: backprop, US Post Office) → HMAX (1999) → AlexNet (2012).

## Limits (Lec 7)
Global context builds up only slowly with depth, and convnets handle sequences poorly. These limits motivate [[attention-and-transformers]].

## Related
[[cnn-architectures]] · [[activation-functions]] · [[visualizing-convnets]] · [[segmentation-and-dense-prediction]] · [[vision-transformer]] · [[graph-neural-networks]] (convolution generalized from grids to graphs)

## Sources
[[lec05-intro-to-convnets]] · [[lec02-history-of-neural-networks]] · [[lec03-neural-networks-and-backprop]] · [[lec06-species-of-convnets]]
