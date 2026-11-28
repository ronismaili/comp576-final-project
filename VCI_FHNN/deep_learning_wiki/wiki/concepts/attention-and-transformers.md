---
title: Attention & the Transformer
type: concept
sources: [lec07-intro-to-transformers, llm-lecture, lec08-gated-rnns]
tags: [attention, transformer, self-attention, cross-attention]
updated: 2026-11-11
---

# Attention & the Transformer

**Attention** is an operation that decides how important each element of a sequence is relative to the other elements. It is **global but selective**. The **Transformer** (Vaswani et al., NeurIPS 2017, "Attention Is All You Need") builds a whole network from attention plus MLPs, with **no convolution and no recurrence**. Transformers are now inside every major LLM and many vision, audio and multimodal models.

## Motivation (Lec 7)
- CNNs: **local connectivity** gathers global context only slowly with depth (good for small datasets), and they handle sequences poorly ([[convolutional-layer]]).
- Make kernels huge or put an MLP over the whole image? One dense layer on a 1 MP image is about **$10^{12}$ parameters**: too much memory and compute.
- Process samples one at a time ([[recurrent-neural-networks]])? Slow and hard to train over long ranges.

## History
2014: attention for machine translation (Bahdanau) → 2015: captioning and visual grounding → 2016: self-attention in MT → **2017: Transformer** → 2018: BERT, GPT-1 → 2020: ViT. Google NMT's LSTM encoder-decoder with attention is the bridge ([[lstm-and-gru]]). The transformer itself came out of machine translation, where attention was needed to **reorder words** between languages.

## Query, key, value
The terms come from **information retrieval**: a query is matched against keys to retrieve values. With learnable $W_q, W_k, W_v$:
$$\text{Attention}(Q,K,V)=\operatorname{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}}\Big)V$$
**Scaled dot product:** dividing by $\sqrt{d_k}$ keeps the logits from growing with dimension, which would saturate the softmax *(rationale background)*.

## Self-attention layer
- $Q$, $K$ and $V$ all come from the same input sequence $X$.
- **Problem:** shuffle the input and the output is shuffled the same way (**permutation equivariance**), so the layer can't tell order. "The dog bit the man" and "the man bit the dog" would look the same. The fix is [[positional-encoding]].
- **Masked (causal) self-attention:** each token attends only to earlier tokens, which is needed for autoregressive LMs *(background)*.
- **Multi-head attention:** $h$ heads, each working on vectors of size $D/h$ (the slide example uses $D/3$). Concatenate the heads and project.

## Transformer block
Input vectors → **multi-head self-attention** → **residual + LayerNorm** → **per-token MLP** → **residual + LayerNorm**. Stack $N$ blocks.
- The residual connection is ResNet's skip ("Remember me?"; [[cnn-architectures]]).
- **LayerNorm** normalizes each token's features ([[normalization]]).
- Modern LLMs put LayerNorm *before* each sublayer (pre-LN) *(background)*.
- In the largest models the MLP is often a **Mixture of Experts** ([[large-language-models]]).

## Encoder, decoder, cross-attention ([[llm-lecture]])
- The original model had **two inputs**: the sentence to translate (encoder, left side) and the translation so far (decoder, right side).
- **Language models use only the right (decoder) side.**
- **Cross-attention** takes queries from one sequence and keys and values from the other. It is still used to **combine modalities**:
  - text + audio (Whisper transcription)
  - text + image (captioning)
  - text + image for robot control (RT-2, Figure-1)
  - text conditioning in diffusion ([[diffusion-and-flow-models]])

## Cost and long context
Attention is **quadratic in sequence length**. That is why ViT uses patches ([[vision-transformer]]) and why long-context methods exist: FlashAttention, Ring Attention, Dual Chunk Attention, PagedAttention, YaRN. See [[llm-inference-and-applications]].

## Pre-training families
- **BERT** (Devlin 2018): an encoder trained with masked-token prediction.
- **GPT** (Radford 2018; Brown 2020, "Language Models are Few-Shot Learners"): a decoder trained on next-token prediction.
- **T5** (Raffel 2019): text-to-text encoder–decoder.

See [[large-language-models]].

## Related
[[positional-encoding]] · [[vision-transformer]] · [[large-language-models]] · [[normalization]] · [[recurrent-neural-networks]] · [[hopfield-networks]] · [[graph-neural-networks]] (a Transformer is a GNN on the complete graph)

## Sources
[[lec07-intro-to-transformers]] · [[llm-lecture]] · [[lec08-gated-rnns]]
