---
title: Recurrent Neural Networks (RNNs) & BPTT
type: concept
sources: [lec07-1-visualizing-convnets-and-rnns, lec08-gated-rnns, lec10-rnn-language-models, lec02-history-of-neural-networks]
tags: [rnn, sequence, bptt, vanishing-gradients]
updated: 2026-10-19
---

# Recurrent Neural Networks

RNNs are networks **with feedback**: the hidden state is fed back as input at the next time step. That suits **sequential and time-series data**. The same weights are applied at every step.

## Formulation (Socher) *(equations background; slide image-only)*
$$h_t=\tanh(W_{hh}h_{t-1}+W_{xh}x_t+b),\qquad \hat y_t=\operatorname{softmax}(W_{hy}h_t)$$
**Unrolled** over time, an RNN is a deep feedforward net with tied weights.

## Architectures by inference task (Karpathy, Murphy)

| Shape | Example |
|---|---|
| one → one | object recognition (no recurrence) |
| one → many | image captioning |
| many → one | action recognition, sentiment |
| many → many (delayed) | machine translation |
| many → many (synced) | object tracking, per-frame labelling |

**Universal expressive power:** RNNs are Turing-complete in principle (Siegelmann & Sontag *(background)*), with results from Bullinaria.

## Historic architectures
[[hopfield-networks|Hopfield]] · Jordan & Elman networks · Echo State Networks (Jaeger; fixed random reservoir, trained readout) · [[lstm-and-gru|LSTM]] · bidirectional RNN · [[lstm-and-gru|GRU]] · Neural Turing Machine (LSTM + external memory).

## Training: backpropagation through time (BPTT)
Apply [[backpropagation]] to the unrolled graph and **sum the gradients for the shared weights over time steps** (Denny Britz tutorial). In practice it is truncated to $k$ steps *(background)*.

## Training issues
- **Exploding and vanishing gradients, and exploding and vanishing activations.**
- **Why:** variance of activations and gradients **grows multiplicatively** (Xu, Huang, Li). $\partial h_T/\partial h_t=\prod_k W^\top\operatorname{diag}(f'(\cdot))$, so if the spectral radius is above 1 it explodes, below 1 it vanishes *(background)*.
- **Exploding fix:** **gradient clipping**, rescaling the gradient if $\lVert g\rVert>\tau$ (Pascanu, Mikolov, Bengio 2013).
- **Vanishing fix:** gated memory ([[lstm-and-gru]], Hochreiter & Schmidhuber).
- **Stabilizing activations:** keep the per-step variance gain near 1, analysed through Taylor expansions of the activation ([[activation-functions]]), plus **layer normalization** ([[normalization]]).

## Variants
- **Bidirectional RNNs:** the output at $t$ depends on both past and future. Two RNNs run in opposite directions and their states are combined.
- **Deep (stacked) RNNs:** the output sequence of one RNN is the input to the next.

## Visualizing and applications
- Karpathy's char-RNN and interpretable cells (quote detection, line length). See [[language-models]].
- Applications are listed in [[lstm-and-gru]].

## Successor
Encoder–decoder RNNs with attention (Google NMT) → **self-attention without recurrence** ([[attention-and-transformers]]).

## Related
[[lstm-and-gru]] · [[language-models]] · [[backpropagation]] · [[normalization]] · [[attention-and-transformers]] · [[wavenet-and-dilated-convolution]]

## Sources
[[lec07-1-visualizing-convnets-and-rnns]] · [[lec08-gated-rnns]] · [[lec10-rnn-language-models]] · [[lec02-history-of-neural-networks]]
