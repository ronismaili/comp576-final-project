---
title: Nuisance Variation & Disentangled Representations
type: concept
sources: [lec01-intro-deep-learning, lec02-history-of-neural-networks, lec05-intro-to-convnets]
tags: [motivation, representation, neuroscience, invariance]
updated: 2026-10-19
---

# Nuisance Variation & Disentangled Representations

This is the course's framing of *why* deep learning is needed. Perception is hard because inputs change a great deal in ways that don't matter for the task. A good representation factors those changes out.

## Definitions

- **Nuisance variation** changes the sensory input but not the task target.
  - Object recognition: location, pose, viewpoint, lighting, expression.
  - Speech recognition: pitch, volume, pace, accent.
  - Nuisances are **task-dependent** and can be implicit.
- A good representation is:
  - **Selective:** sensitive to task-relevant (target) features.
  - **Invariant:** robust to task-irrelevant (nuisance) features.
  - **Multi-task:** useful for many different tasks.
- **"Holy grail of ML":** learn a *disentangled* representation that factors sensory variation into meaningful intrinsic degrees of freedom.

## The brain's solution: untangling object manifolds

DiCarlo et al. (*Neuron*, 2012):
- Each image is a point in a high-dimensional neural population space.
- All identity-preserving transformations of one object form a low-dimensional **object manifold**.
- In early visual areas (retina, LGN, V1) these manifolds are curved and tangled together. The **ventral stream** re-represents them step by step until, in IT cortex, a simple hyperplane (a weighted sum) can separate them.

**Mechanism: alternate selectivity and invariance.** Stack layers of
- AND-like units, which build tuning to feature conjunctions (like V1 simple cells), and
- OR/MAX-like units, which pool over similar AND-units at shifted positions and scales to build tolerance (like complex cells).

This design runs through the Neocognitron, HMAX, SIFT and modern convnets. In a [[convolutional-layer]], convolution is the AND (template matching) and max-pooling is the OR.

## Related
[[convolutional-layer]] · [[cnn-architectures]] · [[early-neuron-models]] · [[autoencoders]] · [[variational-autoencoder]] · [[regularization]] (data augmentation encodes known nuisances)

## Sources
[[lec01-intro-deep-learning]] · [[lec02-history-of-neural-networks]] · [[lec05-intro-to-convnets]]
