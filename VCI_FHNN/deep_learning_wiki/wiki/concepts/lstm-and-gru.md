---
title: LSTM & GRU (Gated RNNs) and Their Applications
type: concept
sources: [lec07-1-visualizing-convnets-and-rnns, lec08-gated-rnns, lec10-rnn-language-models, lec11-deep-reinforcement-learning, lec02-history-of-neural-networks]
tags: [rnn, lstm, gru, gating, applications]
updated: 2026-10-19
---

# LSTM & GRU

Gated RNNs were built to deal with [[recurrent-neural-networks|vanishing gradients]]. **Motivation:** the need to remember certain events for **arbitrarily long periods** (non-Markovian dependencies), and the need to **forget** certain events. Gates let feedback flow at **different, input-dependent strengths**.

## LSTM (Hochreiter & Schmidhuber; Graves & Jaitly formulation)
Three gates (**input, forget, output**) plus a memory cell $c_t$ *(equations background)*:
$$\begin{aligned}
i_t&=\sigma(W_i[x_t,h_{t-1}]+b_i) & f_t&=\sigma(W_f[x_t,h_{t-1}]+b_f) & o_t&=\sigma(W_o[x_t,h_{t-1}]+b_o)\\
\tilde c_t&=\tanh(W_c[x_t,h_{t-1}]+b_c) & c_t&=f_t\odot c_{t-1}+i_t\odot\tilde c_t & h_t&=o_t\odot\tanh(c_t)
\end{aligned}$$
**Preserving gradients:** the cell update is *additive*, so $\partial c_t/\partial c_{t-1}=f_t$. With $f_t\approx1$ the error flows back unchanged, the "constant error carousel". This is the same idea as ResNet skips ([[cnn-architectures]]).

## GRU (Cho et al. 2014)
Two gates:
- **Reset** $r_t$: how to combine the new input with previous memory.
- **Update** $z_t$: how long the previous memory should stay.

$$h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tanh\big(W[x_t,\ r_t\odot h_{t-1}]\big)$$

## LSTM vs. GRU

| | LSTM | GRU |
|---|---|---|
| Gates | 3 (input, forget, output) | 2 (reset, update) |
| Separate memory cell | yes ($c_t$) | **no internal memory** |
| Second nonlinearity on output | yes ($\tanh(c_t)$) | **no** |
| Results (Chung, Gulcehre, Cho, Bengio 2014) | both clearly beat vanilla tanh RNNs; neither consistently wins | fewer parameters |

**Both** remember over longer time spans than vanilla RNNs.

## Applications (Lec 7-1 / Lec 8)
- **Speech recognition:** deep **bidirectional stacked LSTM** infers phonemes from past and future (Graves, Jaitly, Mohamed). Conversational speech reached **human parity** by combining RNNs and CNNs (Xiong et al., Microsoft).
- **NLP:** char-level LMs ([[language-models]]); contextual LSTM (word embeddings + LSTM for sentiment, with a "thought unit").
- **Action recognition:** LRCN, CNN features per frame → LSTM (Donahue et al.).
- **Machine translation:** Google NMT, **encoder and decoder LSTMs + attention** (Wu et al. 2016). This leads into [[attention-and-transformers]].
- **Image captioning:** pretrained CNN features → LSTM generator (Vinyals et al., "Show and Tell").
- **Object tracking:** object detector + LSTM modelling the dynamics of video (Ning et al.).
- **Neural Turing Machines:** an LSTM controller with external memory, analogous to a Turing machine.
- **RL agents:** A3C uses an LSTM as the agent's state ([[policy-gradients-and-actor-critic]]).
- Also: DoomBot (Facebook won the VizDoom competition), ODE2RNN (ODE parameter estimation), and "Benjamin", the LSTM screenwriter.

## Related
[[recurrent-neural-networks]] · [[language-models]] · [[attention-and-transformers]] · [[normalization]] · [[activation-functions]]

## Sources
[[lec07-1-visualizing-convnets-and-rnns]] · [[lec08-gated-rnns]] · [[lec10-rnn-language-models]] · [[lec11-deep-reinforcement-learning]] · [[lec02-history-of-neural-networks]]
