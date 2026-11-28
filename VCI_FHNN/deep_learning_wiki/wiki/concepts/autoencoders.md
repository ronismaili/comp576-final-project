---
title: Autoencoders (Sparse, Denoising, Masked)
type: concept
sources: [lec06-species-of-convnets, lec07-intro-to-transformers]
tags: [unsupervised, self-supervised, representation-learning]
updated: 2026-11-11
---

# Autoencoders

An **autoencoder** is trained to output its own input. An encoder maps $x\to h$ and a decoder maps $h\to\hat x$, and the network minimizes reconstruction error. The latent $h$ (the encoder output) is the learned representation, used for downstream tasks. Learning the identity function is a **trivial solution**, so the model has to be constrained.

## Avoiding the identity
*Question (Lec 6):* what happens if the latent dimension equals the input dimension? The network can just **learn the identity mapping**. Fixes:
1. **Bottleneck:** fewer latent units than inputs, which forces a *compressed* representation.
2. **Sparsity:** constrain the latent layer to be sparse.
3. **Corruption:** denoising or masking (below).

## Sparse autoencoder (Andrew Ng, UFLDL)
Loss = reconstruction error + a sparsity term, e.g. $\beta\sum_j \mathrm{KL}(\rho\,\|\,\hat\rho_j)$ on mean activations, or an L1 penalty *(form background)*.

## Denoising autoencoder (Vincent et al. 2008 *(background)*)
- Corrupt the input, typically with **additive Gaussian noise**, and compute the loss **between the reconstruction and the clean input**.
- Assumption: the latent representation is **robust to nuisance**. See [[nuisance-variation-and-disentangling]].

## Masked autoencoder (He et al. 2021/2022, "Masked Autoencoders Are Scalable Vision Learners")
- **Randomly mask out image patches** (about 75% *(background)*) and predict the full image.
- **Asymmetric design:** a ViT encoder processes **only the visible patches** (no mask tokens), and a lightweight transformer decoder processes the encoded patches **plus mask tokens**. See [[vision-transformer]].
- **Random masking beats grid masking.** Grid sampling is too easy to decode (you can interpolate neighbours), so the representations are worse.
- With strong regularization and a "good recipe", MAE pre-training on ImageNet-1k gives strong fine-tuned accuracy.
- The vision counterpart of BERT's masked language modelling ([[large-language-models]]).

## Limitation leading to VAEs
Conventional AEs have **no explanatory structure in the latent space**, so you can't sample from it to generate new data. See [[variational-autoencoder]].

## Related
[[variational-autoencoder]] · [[vision-transformer]] · [[transfer-learning]] · [[regularization]] · [[diffusion-and-flow-models]] (VAEs as image compressors for latent diffusion) · [[link-prediction]] (graph autoencoders, masked-edge reconstruction)

## Sources
[[lec06-species-of-convnets]] · [[lec07-intro-to-transformers]]
