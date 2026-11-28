---
title: Generative Adversarial Networks (GANs)
type: concept
sources: [lec06-species-of-convnets, lec01-intro-deep-learning, nn-as-splines]
tags: [generative, gan, adversarial]
updated: 2026-10-19
---

# Generative Adversarial Networks (GANs)

A GAN (Goodfellow et al. 2014 *(background)*) trains a **generator** $G$ to map noise $z$ to realistic samples by having it compete with a **discriminator** $D$ that tells real from fake. Unlike [[variational-autoencoder|VAEs]], GANs **predict no explicit distribution**. This avoids strong distributional assumptions and the blurry samples they cause.

## Zero-sum objective *(standard form, background)*
$$\min_G\max_D\ \mathbb E_{x\sim p_{data}}[\log D(x)]+\mathbb E_{z\sim p(z)}[\log(1-D(G(z)))]$$

## Training cycle
1. **Discriminator step:** show a batch of real images (target 1) and a batch of generated images (target 0). Update $D$ to tell them apart.
2. **Generator step:** generate fakes and pass them through $D$. Update $G$ using how well the fakes fooled $D$, pushing toward more realistic samples.

## Controllability
*Can you precisely control which sample a GAN generates* (for example, a face of a given identity)? **No.** The input is random noise. **Conditional GANs** fix this.

## Pix2Pix (Isola et al. 2017)
- **Image-to-image translation** with a conditional GAN: $G$ maps an input image (edges, labels, day) to an output image (photo, night).
- The generator is a U-Net-style encoder–decoder ([[segmentation-and-dense-prediction]]).
- Loss = cGAN loss + **L1 reconstruction loss**. *What happens without L1?* Outputs look sharp but drift from the input structure and ground truth (artifacts). L1 alone gives blurry results *(answer background)*.
- Lec 1 also shows **CycleGAN** (unpaired translation) and **Progressive GANs** (high-res faces).

## Training dynamics: a function-space view ([[nn-as-splines]])
- [[implicit-regularization]] makes it hard for simultaneous GD to approximate **discontinuities**, which leads to **mode collapse**.
- **Deeper discriminators** reduce mode collapse.
- A minimax-guaranteed algorithm (Follow-the-Ridge) helps a little. Adding a **preconditioner** makes the implicit regularization **adaptive**, so discontinuities are fitted sharply and early and mode coverage improves greatly.

## Related
[[variational-autoencoder]] · [[diffusion-and-flow-models]] · [[implicit-regularization]] · [[autoencoders]]

## Sources
[[lec06-species-of-convnets]] · [[lec01-intro-deep-learning]] · [[nn-as-splines]]
