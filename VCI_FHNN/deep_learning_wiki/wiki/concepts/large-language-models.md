---
title: Large Language Models (LLMs)
type: concept
sources: [llm-lecture, lec07-intro-to-transformers, lec10-rnn-language-models]
tags: [llm, transformer, scaling, ecosystem]
updated: 2026-10-19
---

# Large Language Models

An LLM is a large **decoder-only Transformer** ([[attention-and-transformers]]) pretrained on next-token prediction ([[language-models]]) over trillions of [[tokenization|tokens]], then post-trained to follow instructions ([[llm-training-pipeline]]). The [[llm-lecture]] describes the progression from **text completion → chatbots → an arbitrary computational framework**: "computation from language".

## The technology cascade
Math → linear algebra → neural network → Transformer architecture → large language model → Q&A model → chatbot (e.g. ChatGPT).

## Forward pass, end to end
1. **Tokenize** the text into ids ([[tokenization]]).
2. **Embed:** a dictionary from token to vector, giving $N\times d_{model}$.
3. Add **position** information, today usually RoPE ([[positional-encoding]]).
4. Run a stack of **Transformer blocks**, with causal self-attention and MLPs (often Mixture-of-Experts).
5. **De-embed:** multiply the $N\times d$ hidden states by a $d\times V$ matrix (often the transposed embedding) to get **$N\times V$ logits**.
6. **Softmax** each row, giving a distribution over the next token at each position.
7. **Sample** token by token:
   - **greedy** decoding, often with a **temperature** in the softmax;
   - **beam search**, which keeps one unlucky random choice from ruining the sequence;
   - **filtering** tokens (e.g. bad words); top-k/top-p *(background)*.

## Scale
- "Large means really big." GPT-3 had **175B parameters ≈ 700 GB** (fp32).
- Llama-2 was trained on **1T tokens** per the slide (the Llama-2 paper reports 2T *(background)*). Qwen-2 (July 2024) on **7T tokens**.
- "More parameters + more training data = smarter model": the scaling-law view. Until recently it projected steady gains (Nemotron-450B, GPT-4.5). Now there are doubts. See [[llm-limitations-and-safety]].
- At 5–10T tokens, LLMs are **limited by the available public data**. Data quality matters more and more ([[llm-training-pipeline]]).

## Ecosystem snapshot (Dec 2025, per [[llm-lecture]])
- **Best models are proprietary:** Gemini 3 Pro, GPT-5.1, Claude Opus 4.5. They have 100B to 2T+ parameters and need supercomputing clusters to train and run.
- **Open models trail by a tier:**
  - Kimi-K2 Thinking (1T total / 32B active), Qwen3-Max (235B), Llama 4 (288B).
  - Most come in a series such as 300B / 30B / 8B.
- **The best models all use Mixture of Experts** (Shazeer et al. 2017) for the feed-forward layers.
- **Open multimodal models are growing fast:**
  - vision: Qwen3-VL, Kimi-VL, Llama 3.2-Vision;
  - video: SkyReels-V1, LTXVideo, Mochi 1.
- **Clean-data small models:** 7B, 13B, even 3B models do well with careful data (Orca-2, Vicuna, FineWeb). They run on 1–2 GPUs or a CPU (llama.cpp).
- **Architectural exploration:** the Hierarchical Reasoning Model (27M parameters) gets 40.3% on ARC-AGI, beating o1. The Tiny Recursive Model (7M parameters) gets 45%. Both use iterated recursion and a stop policy.

## Ways to think about LLMs (from the lecture's list)
A new form of human–machine interaction; control of computers through language; a revolution in information access; "democratization of computation"; just another hype cycle; emotionally aware machines; machine intelligence; an existential threat.

## Related
[[language-models]] · [[attention-and-transformers]] · [[tokenization]] · [[llm-training-pipeline]] · [[llm-inference-and-applications]] · [[llm-limitations-and-safety]] · [[vision-transformer]] · [[diffusion-and-flow-models]]

## Sources
[[llm-lecture]] · [[lec07-intro-to-transformers]] · [[lec10-rnn-language-models]]
