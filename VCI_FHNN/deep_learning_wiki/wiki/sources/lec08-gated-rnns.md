---
title: "Lecture 8: Gated RNN Architectures & Applications"
type: source
raw: raw/Lec-08.pdf
lecturer: Ankit B. Patel
tags: [rnn, lstm, gru, normalization, applications]
updated: 2026-10-19
---

# Lecture 8: Gated Recurrent Neural Network Architectures & Applications

**Lecturer:** Ankit B. Patel · **Raw:** `raw/Lec-08.pdf` → `raw/md/Lec-08.md`

## Summary

A focused version of the RNN half of [[lec07-1-visualizing-convnets-and-rnns]]. It starts from why RNN training is unstable (multiplicative variance growth), motivates memory that can **remember and forget** over long, non-Markovian horizons, and presents LSTM and GRU. It then covers normalization methods for RNNs and a catalogue of applications. New relative to Lec 7-1: **"Streamlining Normalization"** (Liao, Kawaguchi, Poggio) and short notes on how each application uses the RNN.

## Key points

- **Instability:** the variance of activations and gradients grows multiplicatively with depth/time (Xu, Huang, Li). See [[recurrent-neural-networks]].
- **[[lstm-and-gru]]:** gates let feedback flow at input-dependent strengths, so information can be held for longer. Differences: 2 vs. 3 gates, no internal memory cell in the GRU, no second nonlinearity on the GRU output.
- **Stabilization:** a Taylor-expansion view of activation functions; layer normalization; streamlined normalization for RNNs; a comparison table of normalization techniques. See [[normalization]].
- **Applications and how they use RNNs:**
  - Speech recognition: bidirectional stacked LSTM infers phonemes from past and future. Conversational speech reaches human parity by combining RNNs and CNNs.
  - Char-level NLP; contextual LSTM (word embeddings + LSTM for sentiment).
  - Action recognition: CNN features → LSTM.
  - Google NMT: encoder–decoder LSTMs with attention, the bridge to [[attention-and-transformers]].
  - Image captioning: pretrained CNN + LSTM.
  - Object tracking: detector + LSTM.
  - Neural Turing Machines: LSTM + external memory.
  - WaveNet: stacked dilated layers.

## Concepts touched

[[recurrent-neural-networks]] · [[lstm-and-gru]] · [[normalization]] · [[attention-and-transformers]] · [[wavenet-and-dilated-convolution]]
