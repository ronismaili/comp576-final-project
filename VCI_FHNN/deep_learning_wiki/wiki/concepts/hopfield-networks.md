---
title: Hopfield Networks
type: concept
sources: [lec02-history-of-neural-networks, lec07-1-visualizing-convnets-and-rnns]
tags: [history, recurrent, associative-memory, attractor]
updated: 2026-10-19
---

# Hopfield Networks

A **recurrent** network of binary threshold units with symmetric weights (Hopfield 1982 *(background)*). The dynamics settle into **attractors**, i.e. stored patterns, so it works as **content-addressable / associative memory**: a corrupted or partial cue converges to the nearest stored memory. It appears in Lec 2's history and as the first entry in Lec 7-1's list of RNN architectures.

## Definition *(standard form; slides are image-only)*
- States $s_i\in\{-1,+1\}$, weights $w_{ij}=w_{ji}$, $w_{ii}=0$.
- Update: $s_i\leftarrow\operatorname{sign}\big(\sum_j w_{ij}s_j-\theta_i\big)$, applied asynchronously.
- **Energy** $E=-\tfrac12\sum_{ij}w_{ij}s_is_j+\sum_i\theta_is_i$ never increases under updates, so the network converges to a local minimum (an attractor).

## Engineering the attractors
- **Hebbian storage** of patterns $\xi^\mu$: $w_{ij}=\frac1N\sum_\mu \xi^\mu_i\xi^\mu_j$. This is "fire together, wire together" ([[early-neuron-models]]).
- Capacity is about $0.14N$ patterns before spurious attractors take over *(background)*.

## Legacy
- Part of the RNN lineage: Hopfield → Jordan/Elman → echo state networks → LSTM/GRU ([[recurrent-neural-networks]]).
- Modern Hopfield networks have been shown to be equivalent to transformer attention (Ramsauer et al. 2020 *(background)*). See [[attention-and-transformers]].

## Related
[[recurrent-neural-networks]] · [[early-neuron-models]] · [[attention-and-transformers]]

## Sources
[[lec02-history-of-neural-networks]] · [[lec07-1-visualizing-convnets-and-rnns]]
