---
title: Positional Encoding (Sinusoidal, Learned, RoPE)
type: concept
sources: [lec07-intro-to-transformers, llm-lecture, lec10-rnn-language-models]
tags: [transformer, position, rope]
updated: 2026-10-19
---

# Positional Encoding

Self-attention is **permutation-equivariant**: shuffle the inputs and the outputs shuffle the same way. On its own it can't use word order ([[attention-and-transformers]]). Positional encodings put order information back into the token vectors.

## Requirements (Lec 7)
- **Unique** for each position (not cyclic within the sequence lengths used).
- **Bounded** in value.

## Sinusoidal encoding (Vaswani et al. 2017)
With position $pos$, component index $i$ and embedding dimension $d_{model}$, even and odd components use different formulas:
$$PE_{(pos,2i)}=\sin\!\big(pos/10000^{2i/d_{model}}\big),\qquad PE_{(pos,2i+1)}=\cos\!\big(pos/10000^{2i/d_{model}}\big)$$
It is **added** to the token embedding. Different frequencies make every position unique and keep the values in $[-1,1]$. Relative offsets correspond to linear maps (rotations), which helps the model attend by relative position *(background)*.

## Learned absolute embeddings
A trainable vector per position (BERT, GPT-2, ViT) *(background)*.

## RoPE: Rotary Positional Encoding (Su et al. 2021)
- "Most common technique today" ([[llm-lecture]]). See blog.eleuther.ai/rotary-embeddings.
- **Rotates** query and key vectors by a position-dependent angle, so that $q_m^\top k_n$ depends only on the **relative offset** $m-n$ *(mechanism background)*.
- **YaRN** (Peng 2023) changes the RoPE frequencies to **extend the context window after training** ([[llm-inference-and-applications]]).

## "Sequences, or a memory address space?"
The [[llm-lecture]] asks whether position embeddings mark order in a sequence or act more like **addresses** in a memory the model reads with attention. It's a useful way to think about long contexts.

## In vision
ViT adds learned 1-D position embeddings to the flattened patch sequence ([[vision-transformer]]). The LLM lecture asks why 2-D position encodings aren't used for image patches ([[tokenization]]).

## Related
[[attention-and-transformers]] · [[tokenization]] · [[vision-transformer]] · [[llm-inference-and-applications]]

## Sources
[[lec07-intro-to-transformers]] · [[llm-lecture]]
