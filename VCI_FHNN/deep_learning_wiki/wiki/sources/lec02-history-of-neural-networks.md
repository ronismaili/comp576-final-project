---
title: "Lecture 2: A Brief History of Neural Networks"
type: source
raw: raw/Lec-02_f20.pdf
lecturer: Ankit B. Patel
tags: [history, neuroscience, perceptron, backprop, hopfield]
updated: 2026-10-19
---

# Lecture 2: A Brief History of Neural Networks

**Lecturer:** Ankit B. Patel · **Term:** Fall 2020 · **Raw:** `raw/Lec-02_f20.pdf` → `raw/md/Lec-02_f20.md`

## Summary

A historical walk from biological neurons to the 2012 ImageNet moment. Its main lesson is that **expressibility does not imply learnability**. McCulloch–Pitts networks can express any Boolean function, but that tells us nothing about how a network could *learn* one. Each era added a missing piece: a learning rule (Hebb, Rosenblatt), a reason for depth (XOR), a brain-inspired architecture (Hubel & Wiesel → Neocognitron), memory (Hopfield), an efficient training algorithm (backprop), and finally the scale needed (GPUs + ImageNet).

## Key points

- **Biological neurons:** excitatory and inhibitory communication.
- **[[early-neuron-models|McCulloch–Pitts neurons]] (1943):** threshold logic units. Networks of them have universal Boolean expressive power. Aside: the "tragic story of Walter Pitts" (Nautilus).
- **Expressibility vs. learnability:** illustrated with a spline picture. A function can be easy to express but hard to learn because there are "not enough breakpoints nearby and [the network is] not able to move them" (a forward reference to [[neural-nets-as-splines]]).
- **Hebb's postulate:** neurons that fire together wire together, an early learning rule.
- **Hubel & Wiesel (1962):** simple and complex cells in cat V1 (Nobel Prize). This is the origin of the alternating selectivity/invariance idea behind [[convolutional-layer|convnets]].
- **Perceptron (Rosenblatt, 1957):** the first architecture that came with a learning algorithm.
- **Minsky & Papert's "deathblow":** XOR is not linearly separable. The proof is by contradiction.
- **Neocognitron (Fukushima):** precursor to modern convnets. Key idea: **alternating selectivity and invariance** (DiCarlo et al., 2012, serial-chain discriminative models).
- **[[hopfield-networks]]:** recurrent nets with engineered attractors that act as associative memory.
- **[[backpropagation]] history (1960–86):** Kelley (1960) and Bryson (1961) in control theory → S. Dreyfus chain-rule derivation (1962) → Linnainmaa's automatic differentiation (1970) → Werbos brings it to NNs (1974) → Rumelhart, Hinton & Williams learn hidden representations (1986).
- **LeCun (1989):** convnets for US Post Office digit recognition.
- **[[lstm-and-gru|LSTM]]:** Hochreiter & Schmidhuber (listed on the slide as 1992; the canonical paper is 1997 *(background)*).
- **Scale:** GPUs for DL from 2006 (Nvidia dominant; Google TPUs), the ImageNet dataset, and convnets dominating the 2012 challenge.
- **Conclusion:** NN history touches neuroscience, cognitive science, logic and optimization, and many old ideas are resurging.

## Concepts touched

[[early-neuron-models]] · [[universal-approximation]] · [[hopfield-networks]] · [[backpropagation]] · [[convolutional-layer]] · [[lstm-and-gru]] · [[nuisance-variation-and-disentangling]]
