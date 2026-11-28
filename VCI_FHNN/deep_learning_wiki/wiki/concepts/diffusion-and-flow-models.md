---
title: Diffusion Models & Continuous Normalizing Flows
type: concept
sources: [llm-lecture]
tags: [generative, diffusion, flows, multimodal]
updated: 2026-10-19
---

# Diffusion Models & Continuous Normalizing Flows

The two families behind modern image, video and audio generation, covered in the [[llm-lecture]]. The lecture's view is that multimodal generation is **decoupling from next-token prediction**: diffusion and CNFs handle images, video and audio better than autoregressive LMs.

## Diffusion
- **Forward process:** progressively add Gaussian noise (the lecture's word: "blur") until the image is white noise.
- **Reverse process:** train a network (now usually a **transformer**) to undo one noising step at a time. Generate by starting from noise and iterating.
- Usually a **VAE first compresses the image** to a latent, and diffusion runs in latent space ([[variational-autoencoder]]).
- Reference: Lilian Weng, "What are Diffusion Models?" (2021).

### Classifier-free guidance (Ho & Salimans 2021)
- Each denoising step moves $(1+w)$ toward the caption-conditioned prediction and $w$ away from the unconditional ("average image") prediction: $\tilde\epsilon=(1+w)\,\epsilon_\theta(z,c)-w\,\epsilon_\theta(z)$.
- $\epsilon_\theta(z,c)$ is a transformer that combines image and text through **cross-attention** ([[attention-and-transformers]]).
- **Uses:** text-to-image (Midjourney, ChatGPT), captioning, audio generation, and **world models for RL** (Diffusion World Models, Ding 2024).

## Continuous normalizing flows (CNFs)
- Transport a base distribution (a Gaussian) to the target distribution (e.g. a sequence of video frames). The lecture describes this via the earth-mover (Wasserstein) / optimal-transport metric.
- The flow is a **time derivative (velocity field)**, commonly modelled by a deep transformer. Roots: Neural ODEs (Chen et al.; the slide says 2019, the NeurIPS paper is 2018 *(background)*), OT-Flow (Onken 2021).
- **Flow Matching** (Lipman 2023) trains this velocity field without simulation *(background)*.
- **Uses:** Meta **MovieGen** (video, 2024) and **Voicebox** (audio, 2023).

## Comparison with other generative models

| Model | Density | Sampling | Known issue |
|---|---|---|---|
| [[variational-autoencoder\|VAE]] | Explicit (ELBO) | 1 pass | Blurry |
| [[generative-adversarial-networks\|GAN]] | Implicit | 1 pass | Mode collapse, unstable training |
| Diffusion | Implicit via score/noise prediction | Many steps | Slow sampling *(background)* |
| CNF / flow matching | Explicit via ODE | ODE solve | — |
| Autoregressive ([[wavenet-and-dilated-convolution\|WaveNet]], LLMs) | Explicit | Sequential | Slow for long outputs |

## Related
[[variational-autoencoder]] · [[generative-adversarial-networks]] · [[attention-and-transformers]] · [[large-language-models]] · [[vision-transformer]]

## Sources
[[llm-lecture]]
