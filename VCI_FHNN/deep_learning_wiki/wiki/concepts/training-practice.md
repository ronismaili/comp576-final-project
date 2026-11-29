---
title: Training Practice (Preprocessing, Hyperparameters, Monitoring)
type: concept
sources: [lec05-intro-to-convnets]
tags: [practice, hyperparameters, debugging]
updated: 2026-11-11
---

# Training Practice

Practical advice from Lec 5 for getting a network to train. Use this page as a checklist; the linked pages go into each technique.

## Checklist
1. **Start from a pretrained model** if you can ([[transfer-learning]]).
2. **Preprocess:** zero-centre and normalize. PCA and whitening are possible, but for images **just subtract the mean**.
3. **Augment** with crops and flips ([[regularization]]).
4. **Pick the activation:** ReLU-family ([[activation-functions]]).
5. **Initialize properly:** He init for ReLU ([[weight-initialization]]).
6. **Pick the optimizer:** Adam by default, SGD + momentum as the alternative; anneal the learning rate ([[gradient-descent-and-optimizers]]).
7. **Normalize** with BatchNorm ([[normalization]]).
8. **Regularize** with dropout, weight decay and ensembles ([[regularization]]).

## Monitoring the learning process
- **Check the initial loss.** With small weights, softmax over $C$ classes should give loss ≈ $\ln C$ (2.3 for CIFAR-10) *(background value)*. Adding regularization should raise it.
- **Overfit a very small subset** (e.g. 20 examples) to ~0 loss before full training. If you can't, there's a bug.
- **Read the loss curve:**
  - Too-high lr: the loss explodes or plateaus high.
  - Too-low lr: slow, nearly linear decrease.
  - Bad init: a long flat start, then a sudden drop *(interpretations are background)*.
- Watch the gap between train and val accuracy. A big gap means overfitting, so add regularization or data. No gap means you can increase capacity.

## Hyperparameter optimization
*(Slides are image-only; standard advice is background.)*
- Go **coarse → fine**: a few epochs per trial at first, then longer runs in the promising region.
- Prefer **random search** over grid search (Bergstra & Bengio 2012), and sample lr and regularization on a **log scale**.
- Watch for best values sitting at the edge of the search range.

## Related
[[gradient-descent-and-optimizers]] · [[regularization]] · [[normalization]] · [[weight-initialization]] · [[transfer-learning]] · [[small-sample-evaluation]] (baselines and CV at tiny n)

## Sources
[[lec05-intro-to-convnets]]
