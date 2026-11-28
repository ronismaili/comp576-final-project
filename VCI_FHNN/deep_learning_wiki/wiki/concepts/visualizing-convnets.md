---
title: Visualizing & Understanding ConvNets
type: concept
sources: [lec07-1-visualizing-convnets-and-rnns, lec01-intro-deep-learning]
tags: [interpretability, visualization, deepdream, style-transfer]
updated: 2026-10-19
---

# Visualizing & Understanding ConvNets

Methods for seeing what a trained convnet has learned, and for using that knowledge generatively.

## Deconvolutional networks (Zeiler & Fergus 2014)
- Project a chosen activation back to pixel space by reversing the network: unpool with switches, rectify, then apply transposed filters.
- Shows a feature hierarchy: edges and colours → textures → object parts → whole objects *(characterization is background)*.

## Activity maximization / saliency maps (Simonyan et al. 2014)
- **Class model visualization:** gradient *ascent* on the input image to maximize a class score.
- **Saliency map:** $|\partial S_c/\partial x|$ shows which pixels most affect the class score *(background)*.

## DeepDream (Google, "Inceptionism")
Gradient ascent to amplify whatever a layer already detects. To get images humans can read, you need:
- activity maximization (gradient ascent)
- L2 regularization
- Gaussian blur
- clipping
- multiple scales ("octaves")

Code: github.com/google/deepdream. Demos include the "dumbbell" class across AlexNet, VGG and GoogLeNet, a goldfish video and an infinite zoom.

## Texture synthesis & neural style transfer (Gatys, Ecker, Bethge 2015)
- **Texture** = **Gram matrices** of feature maps $G^l_{ij}=\sum_k F^l_{ik}F^l_{jk}$, which keep feature correlations and discard spatial layout *(background)*.
- **Style transfer:** optimize an image to match the *content* features of a photo and the *style* Gram matrices of a painting. Lec 1 describes this as coarse-scale content from one image and fine-scale style from another. It shows that DCNs learn multi-scale representations.

## Modern circuits work
Chris Olah and the OpenAI Circuits team visualize early GoogLeNet features (distill.pub/2020/circuits). See also hidden-state analyses of trained RNNs and BERT in [[lec01-intro-deep-learning]].

## Related
[[convolutional-layer]] · [[cnn-architectures]] · [[backpropagation]] (input gradients) · [[neural-nets-as-splines]] (function-space probing)

## Sources
[[lec07-1-visualizing-convnets-and-rnns]] · [[lec01-intro-deep-learning]]
