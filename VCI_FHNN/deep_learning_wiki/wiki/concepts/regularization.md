---
title: Regularization (Dropout, Data Augmentation, Ensembles)
type: concept
sources: [lec05-intro-to-convnets, lec06-species-of-convnets]
tags: [regularization, dropout, augmentation, ensembles]
updated: 2026-11-11
---

# Regularization

Techniques that reduce overfitting so the model generalizes. The lectures cover explicit methods (dropout, augmentation, weight decay, ensembles). Training also has **implicit** biases that regularize even without these methods. See [[implicit-regularization]].

## Data augmentation
- **Training:** random crops and horizontal flips. AlexNet also used resizing and random intensity shifts ([[cnn-architectures]]).
- **Testing:** average predictions over 10 versions of the image (4 corner crops + the centre crop, each also flipped).
- Augmentation **reduces overfitting** by encoding known [[nuisance-variation-and-disentangling|nuisances]] the model should be invariant to.

## Dropout
*(The slides are image-only; mechanism is background.)*
- During training, zero each hidden unit with probability $p$, giving a random "thinned" network per batch.
- At test time use all units and scale activations (or use "inverted dropout" during training).
- Effects: discourages co-adaptation and acts like an ensemble of exponentially many sub-networks.
- One of AlexNet's key innovations.

## Weight decay
The $\frac\lambda2\lVert W\rVert^2$ term in the objective ([[neural-network-basics]]).

## Model ensembles
- Train several independent models and average their predictions. This typically gains a few percent *(background)*.
- **Added benefit:** ensembles **estimate uncertainty or confidence** in a prediction.
- Cheaper variants: checkpoint ensembles, Polyak averaging *(background)*.

## Other regularizers
- **Sparsity penalties** and **noise injection** in [[autoencoders]] (sparse and denoising AEs).
- Batch normalization has a mild regularizing effect ([[normalization]]).

## Related
[[training-practice]] · [[normalization]] · [[implicit-regularization]] · [[transfer-learning]] · [[small-sample-evaluation]] (deep learning at n ≈ 50)

## Sources
[[lec05-intro-to-convnets]] · [[lec06-species-of-convnets]]
