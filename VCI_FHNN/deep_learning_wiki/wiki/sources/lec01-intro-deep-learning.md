---
title: "Lecture 1: Introduction to Deep Machine Learning"
type: source
raw: raw/Lec-01_f20.pdf
lecturer: Ankit B. Patel
tags: [intro, motivation, neuroscience, applications]
updated: 2026-10-19
---

# Lecture 1: Introduction to Deep Machine Learning

**Lecturer:** Ankit B. Patel (Baylor College of Medicine Neuroscience; Rice ECE/CS) · **Term:** Fall 2020 (online) · **Raw:** `raw/Lec-01_f20.pdf` → `raw/md/Lec-01_f20.md`

## Summary

The opening lecture argues *why* deep learning is needed. Perception is hard because of [[nuisance-variation-and-disentangling|nuisance variation]]: changes that alter the input but not the label (pose, lighting, pitch, accent). The goal of learning is a representation that is **selective** to task-relevant features, **invariant** to nuisances, and **useful for many tasks**, which the lecture calls "the holy grail": a disentangled representation. The brain's ventral visual stream (DiCarlo et al., 2012) is the motivating example. It untangles object manifolds layer by layer, alternating selectivity (AND-like) and invariance (OR/MAX-like) operations. That is the same design as the Neocognitron, HMAX, SIFT and modern convnets.

The rest is a tour of what deep nets can do, plus a preview of the instructor's research on opening the black box.

## Key points

- **Neural network, defined loosely:** layers alternating linear and nonlinear transformations, with high expressive power and loose inspiration from the brain. See [[neural-network-basics]].
- **2012 turning point:** Krizhevsky et al. (AlexNet) win ImageNet (1.2M labelled images). Transfer learning then pushes many other vision benchmarks forward. See [[cnn-architectures]].
- **Application tour:** object and face recognition, neural style transfer (Gatys et al., 2015; [[visualizing-convnets]]), medical imaging, Atari and AlphaGo ([[deep-q-networks]], [[deep-rl-applications]]), self-driving, robotics, GANs (CycleGAN, Progressive GAN; [[generative-adversarial-networks]]), char-RNN generating Shakespeare, wiki markup, Linux source and algebraic topology LaTeX ([[language-models]]).
- **DL ↔ neuroscience:**
  - Face patches in macaque cortex can be linearly decoded to reconstruct faces (Chang & Tsao, *Cell* 2017). A CNN trained for view-invariant identity shows the same "axis coding" as AM neurons.
  - Hidden-state analysis of trained networks shows how they solve formal-language tasks (Michalenko et al., ICLR 2019), and BERT appears to encode parse trees.
- **Opening the black box:** previews of [[implicit-regularization]] and the [[neural-nets-as-splines]] research, GAN learning dynamics, and the OpenAI Circuits work visualizing GoogLeNet.
- **Course mission:** "Less theory, more doing." Jump-start the use of DL in your own research, with some theory near the end.

## Concepts touched

[[nuisance-variation-and-disentangling]] · [[neural-network-basics]] · [[cnn-architectures]] · [[visualizing-convnets]] · [[generative-adversarial-networks]] · [[language-models]] · [[implicit-regularization]] · [[neural-nets-as-splines]]
