---
title: "Lecture 5: Building and Training ConvNets"
type: source
raw: raw/Lec-05_intro2cnn.pdf
lecturer: Salman S. Khan
tags: [cnn, training, optimization, initialization, regularization, normalization]
updated: 2026-10-19
---

# Lecture 5: Building and Training ConvNets

**Lecturer:** Salman S. Khan (Rice ECE) · **Raw:** `raw/Lec-05_intro2cnn.pdf` → `raw/md/Lec-05_intro2cnn.md` · Many figures adapted from CS231n (Fei-Fei Li, Karpathy, Johnson).

## Summary

A practical lecture in two halves. **Building** a convnet covers convolutional layers, activations and max-pooling. **Training** one is a recipe book: transfer learning first, then preprocessing, augmentation, activation choice, weight initialization, optimizers, learning-rate annealing, dropout, batch norm, ensembles, hyperparameter search and monitoring the loss curve.

## Key points

- **CNN history:** Hubel & Wiesel 1962 (S cells → template matching, C cells → pooling), Fukushima's Neocognitron 1979 (unsupervised), LeCun 1989 (backprop on a Neocognitron-style net, used by the US Post Office), Riesenhuber & Poggio's HMAX 1999, AlexNet 2012.
- **Why convolution:** local connectivity, parameter sharing and translation equivariance. Exercise: what structure does the convolution matrix have? (Toeplitz/circulant, which allows FFT-based algorithms *(background)*.) See [[convolutional-layer]].
- **Max-pooling** gives some invariance. After a 1-pixel shift, about 50% of pooled outputs are unchanged (Goodfellow et al., 2016).
- **First lesson: [[transfer-learning]].**
- **Preprocessing:** zero-centre and normalize, or PCA/whiten. For images in practice, just centre. **Augmentation:** random crops and flips during training; 10-crop averaging at test. Augmentation reduces overfitting. See [[regularization]].
- **[[activation-functions]]:** sigmoid, tanh, ReLU ("dead" in the negative region), Leaky ReLU, ELU, Maxout.
- **[[weight-initialization]]:** zero init kills gradients. `0.01*randn` collapses activations in a 10-layer tanh net. Xavier ($\mathrm{Var}(w)=1/n_{in}$) assumes linear, zero-mean activations and breaks under ReLU. He init ($\mathrm{Var}(w)=2/n_{in}$) fixes that.
- **[[gradient-descent-and-optimizers|Optimizers]]:** batch vs. stochastic vs. mini-batch SGD, momentum, Nesterov, Adagrad, RMSProp, Adam ("most recommended"; the default). L-BFGS if full-batch is affordable. Anneal the learning rate.
- **[[regularization|Dropout]]**, **[[normalization|batch normalization]]**, and **model ensembles**, which also estimate uncertainty.
- **[[training-practice|Hyperparameter search and monitoring]]:** check the initial loss is reasonable, overfit a tiny subset first, read the shape of the loss curve.

## Concepts touched

[[convolutional-layer]] · [[activation-functions]] · [[weight-initialization]] · [[gradient-descent-and-optimizers]] · [[regularization]] · [[normalization]] · [[transfer-learning]] · [[training-practice]]
