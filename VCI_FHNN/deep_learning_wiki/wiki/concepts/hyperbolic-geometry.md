---
title: Hyperbolic Geometry for Embeddings
type: concept
sources: [vci-meg-report-draft, vci-aazhang-talk-outline, net-sci-pd-eeg-fhnn, baker-2024-hyperbolic-meg-scd, ramirez-2025-fhnn-aging]
tags: [final-project, geometry, embeddings, hierarchy, representation-learning]
updated: 2026-11-16
---

# Hyperbolic Geometry for Embeddings

**Hyperbolic space** has constant negative curvature, and its volume grows **exponentially** with radius. A tree also grows exponentially with depth, so hierarchical, scale-free graphs embed in a few hyperbolic dimensions with low distortion, where Euclidean space would need many dimensions. Hyperbolic embeddings have a natural reading: **distance from the origin (radius) ≈ depth in the hierarchy**. Hub nodes sit near the centre and peripheral nodes near the boundary. This page covers the geometry. [[hyperbolic-neural-networks]] covers the layers built on it.

## Why negative curvature helps (from the sources)
- Brain networks are described as scale-free and hierarchical, with node counts growing exponentially down the hierarchy. That exceeds the polynomial volume growth of $\mathbb{R}^n$ and forces distortion.
- Hyperbolic embeddings preserve local and global structure even in low dimensions.
- The radius yields one scalar per node. In prior MEG work it beat conventional graph metrics for age prediction and for classifying subjective cognitive decline ([[ramirez-2025-fhnn-aging]], [[baker-2024-hyperbolic-meg-scd]]). Neither compared against a size-matched Euclidean model on the classification task.
- **PD hdEEG ([[net-sci-pd-eeg-fhnn]]):** in example subjects, PD nodes sit nearer the disk centre (smaller radii) than control nodes, more clearly for PLV than AEC. That is qualitative, from 2-D projections only. The authors note that the radius depends on curvature, normalization and training dynamics, so group claims need subject-level statistics.

## Models of the same space *(background)*
Curvature $K=-1$ throughout.
- **Lorentz (hyperboloid) model:** $\mathbb{L}^n=\{x\in\mathbb{R}^{n+1}:\langle x,x\rangle_{\mathcal L}=-1,\ x_0>0\}$ with Minkowski product $\langle x,y\rangle_{\mathcal L}=-x_0y_0+\sum_{i\ge1}x_iy_i$.
  - Distance $d(x,y)=\operatorname{arcosh}(-\langle x,y\rangle_{\mathcal L})$.
  - Radius from the origin $o=(1,0,\dots,0)$: $r=\operatorname{arcosh}(x_0)$.
  - It is numerically stable, which is why FHNNs use it.
- **Poincaré ball:** $\mathbb{B}^n=\{\|x\|<1\}$, $d(x,y)=\operatorname{arcosh}\!\Big(1+\frac{2\|x-y\|^2}{(1-\|x\|^2)(1-\|y\|^2)}\Big)$, radius $r=2\operatorname{artanh}\|x\|$.
  - Used for **visualization** (the Poincaré disk in 2-D).
  - Map from Lorentz: $x\mapsto x_{1:n}/(1+x_0)$.
- **Exponential growth:** a circle of radius $r$ in $\mathbb{H}^2$ has circumference $2\pi\sinh r\sim\pi e^r$, compared with $2\pi r$ in the plane.
- **Exp/log maps** move between the manifold and its tangent (Euclidean) space at a point. Earlier hyperbolic nets did their linear algebra in the tangent space.

## Connections to the course
- **[[word-embeddings]]:** Poincaré embeddings (Nickel & Kiela 2017) embedded WordNet's noun hierarchy in a few hyperbolic dimensions, beating much larger Euclidean embeddings. This is word2vec-style training on a curved space *(background)*.
- **[[siamese-networks-and-face-recognition|Metric learning]]:** embeddings are compared by distance, but the distance is geodesic rather than Euclidean.
- **[[nuisance-variation-and-disentangling|Representation geometry]]:** choosing the embedding space is an inductive bias, in the same way as choosing convolution.

## Caution for the final project
- "Radius = hierarchy" is the interpretive claim the approach rests on. On a sparse binarized graph, radius may be close to a monotone function of **degree**. The degree control in [[vci-aazhang-talk-outline]] tests this, and a Euclidean-embedding ablation would test whether curvature matters at all.

## Related
[[hyperbolic-neural-networks]] · [[graph-neural-networks]] · [[link-prediction]] · [[word-embeddings]] · [[final-project]]

## Sources
[[vci-meg-report-draft]] · [[vci-aazhang-talk-outline]] · [[net-sci-pd-eeg-fhnn]]
