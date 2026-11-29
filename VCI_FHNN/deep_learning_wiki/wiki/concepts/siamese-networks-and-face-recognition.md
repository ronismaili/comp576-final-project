---
title: Siamese Networks & Face Recognition (DeepFace, FaceNet)
type: concept
sources: [lec06-species-of-convnets, lec01-intro-deep-learning]
tags: [metric-learning, siamese, faces, embeddings]
updated: 2026-11-11
---

# Siamese Networks & Face Recognition

**Siamese networks** run two (or three) inputs through the *same* weight-shared network and compare their embeddings. They learn **similarity** for discrimination and matching, rather than a fixed set of classes.

## Siamese / metric learning *(loss forms are background)*
- **Contrastive loss:** pull matching pairs together and push non-matching pairs at least a margin $m$ apart.
- **Triplet loss** (FaceNet): $\max(0,\ \lVert f(a)-f(p)\rVert^2-\lVert f(a)-f(n)\rVert^2+\alpha)$ for an anchor, a positive and a negative.
- Uses: verification ("same person?"), retrieval, clustering, and stereo patch matching ([[segmentation-and-dense-prediction]]).

## DeepFace (Taigman et al., Facebook 2014)
3-D alignment (frontalization) followed by a deep net with locally connected layers *(details background)*. It approached human-level face verification.

## FaceNet (Schroff et al., Google 2015)
- Learns a compact embedding directly with triplet loss.
- Labeled Faces in the Wild: **98.87% ± 0.15** without alignment, **99.63% ± 0.09** with alignment.
- YouTube Faces DB: **95.12% ± 0.39**, state of the art at the time.
- The **embeddings can be used to cluster faces**.

## Link to neuroscience
- Lec 1: macaque face-patch neurons encode faces along **axes** of a face space, and faces can be linearly decoded from them (Chang & Tsao 2017).
- A CNN trained for view-invariant identity shows the same axis coding.

## The same idea at scale
CLIP's contrastive image–text training is a two-tower similarity model ([[vision-transformer]]).

## Related
[[cnn-architectures]] · [[vision-transformer]] · [[word-embeddings]] (also similarity-based embeddings) · [[hyperbolic-neural-networks]] (margin loss on hyperbolic distances)

## Sources
[[lec06-species-of-convnets]] · [[lec01-intro-deep-learning]]
