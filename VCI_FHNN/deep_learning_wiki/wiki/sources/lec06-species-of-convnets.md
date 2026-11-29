---
title: "Lecture 6: Species of ConvNets"
type: source
raw: raw/Lec-06_cnnspecies.pdf
lecturer: Salman S. Khan
tags: [cnn, architectures, segmentation, autoencoder, vae, gan, wavenet]
updated: 2026-10-19
---

# Lecture 6: Species of ConvNets

**Lecturer:** Salman S. Khan · **Raw:** `raw/Lec-06_cnnspecies.pdf` → `raw/md/Lec-06_cnnspecies.md`

## Summary

A survey of convnet families, organized as **supervised** (recognition, similarity, segmentation, stereo, speech synthesis, medical imaging) and **unsupervised/generative** (autoencoders, masked autoencoders, VAEs, GANs, Pix2Pix).

## Key points (supervised)

- **[[cnn-architectures]]:**
  - **AlexNet:** 5 conv + 3 FC, 60M parameters, 2 GTX 580 GPUs, ReLU, dropout, augmentation, LRN. Made possible by ImageNet, GPUs and better training.
  - **VGG:** deep stacks of 3×3 convs (two 3×3 layers = one 5×5 receptive field with fewer parameters). VGG-16 has 138M parameters, VGG-19 has 144M.
  - **GoogLeNet:** wider, multi-scale, 1×1 convs for dimension reduction, auxiliary losses.
  - **ResNet:** skip connections keep gradients from vanishing; 50- and 101-layer versions.
- **[[siamese-networks-and-face-recognition]]:** similarity learning. DeepFace; FaceNet reaches 99.63% on LFW with alignment and 95.12% on YouTube Faces; its embeddings cluster faces.
- **[[segmentation-and-dense-prediction]]:** the output is a label map, not a vector. FCN (why not just upsample the last layer? It is too low-res, hence skip fusion). U-Net won ISBI 2015: the encoder holds high-res structure, the decoder holds high-level concepts. Also BRATS 2015 brain-tumour segmentation.
- **Stereo matching** with convnets (Žbontar & LeCun): match patches between the left and right images; the disparity gives depth.
- **[[wavenet-and-dilated-convolution|WaveNet]]:** an autoregressive speech model $p(x_t\mid x_{<t})$ built on **dilated causal convolutions**, conditionable on speaker identity or pitch.

## Key points (unsupervised / generative)

- **[[autoencoders]]:** without a bottleneck or sparsity constraint they learn the identity. Sparse AE (Andrew Ng), denoising AE (reconstruct the clean input from a noisy one), masked autoencoders (He et al., 2022; random masking beats grid masking, which is too easy).
- **[[variational-autoencoder]]:** latent-variable model with prior $\mathcal N(0,I)$, Gaussian encoder $q(z|x)$ and decoder $p(x|z)$. Loss = KL(posterior ‖ prior) + data consistency. Uses the reparameterization trick. Drawback: blurry samples.
- **[[generative-adversarial-networks]]:** implicit density and a zero-sum game, trained by alternating D and G steps. A plain GAN cannot control *which* sample it produces (the input is noise). Pix2Pix (conditional GAN) adds an L1 loss.

## Concepts touched

[[cnn-architectures]] · [[siamese-networks-and-face-recognition]] · [[segmentation-and-dense-prediction]] · [[wavenet-and-dilated-convolution]] · [[autoencoders]] · [[variational-autoencoder]] · [[generative-adversarial-networks]]
