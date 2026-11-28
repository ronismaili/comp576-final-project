---
title: "Lecture 7 (Patel): Visualizing ConvNets & Intro to RNNs"
type: source
raw: raw/Lec-07-1.pdf
lecturer: Ankit B. Patel
tags: [visualization, deepdream, style-transfer, rnn, lstm, gru, bptt]
updated: 2026-10-19
---

# Lecture 7 (Patel): Understanding & Visualizing ConvNets, and Intro to RNNs

**Lecturer:** Ankit B. Patel · **Term:** Fall 2020 · **Raw:** `raw/Lec-07-1.pdf` → `raw/md/Lec-07-1.md`

## Summary

Two halves. The first covers **interpreting convnets**: deconvnets (Zeiler & Fergus), saliency/activity maximization (Simonyan), DeepDream and neural style transfer (Gatys). The second **introduces recurrent networks**: definitions, architectures for different inference tasks, BPTT, exploding and vanishing gradients, LSTM and GRU, layer norm, bidirectional and deep RNNs, Karpathy's char-RNN, and applications. Most of the RNN half reappears in [[lec08-gated-rnns]].

## Key points

- **[[visualizing-convnets]]:**
  - Deconvnet feature visualization.
  - Activity maximization (saliency maps).
  - DeepDream needs gradient ascent plus L2 regularization, Gaussian blur, clipping and multiple octaves to make human-viewable images. It looks different across AlexNet, VGG and GoogLeNet ("dumbbell" example).
  - Texture synthesis and style transfer combine the content of one image with the style of another.
- **[[recurrent-neural-networks|RNNs]]:** networks with feedback, suited to sequences and time series. Historic architectures: Hopfield, Jordan/Elman, Echo State Networks, LSTM, bidirectional RNN, GRU, Neural Turing Machine.
- **Architectures by task** (Karpathy/Murphy): one-to-many (captioning), many-to-one (action recognition), many-to-many (translation, tracking).
- **Training:** backprop through time. Gradients and activations explode or vanish because variance grows multiplicatively (Xu, Huang, Li). Fix exploding gradients with **gradient clipping** (Pascanu 2013).
- **[[lstm-and-gru]]:** LSTM has 3 gates (input, forget, output). GRU has 2 gates (reset, update), no separate memory cell, and no second output nonlinearity. Chung et al. compare them.
- **[[normalization|Layer normalization]]** (Ba, Kiros, Hinton) stabilizes hidden-state dynamics.
- **Bidirectional and deep (stacked) RNNs.**
- **Karpathy's char-RNN** on *War and Peace* (samples at iterations 100, 300, 2000) and interpretable neurons. See [[language-models]].
- **Applications:** speech recognition (deep bidirectional LSTM; human parity in conversational speech), NLP, action recognition (LRCN), Google NMT, image captioning (Vinyals), object tracking, Neural Turing Machines, WaveNet, DoomBot, ODE2RNN for ODE parameter estimation.

## Concepts touched

[[visualizing-convnets]] · [[recurrent-neural-networks]] · [[lstm-and-gru]] · [[normalization]] · [[language-models]] · [[hopfield-networks]] · [[wavenet-and-dilated-convolution]]
