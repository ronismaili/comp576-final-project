---
title: "Guest Lecture: Large Language Models (Dec 2025)"
type: source
raw: "raw/LLM_Lecture_120325 - Google Slides.pdf"
lecturer: unnamed guest (slides reuse "Conexxus: Generative AI in Business" material)
date: 2025-12-03
tags: [llm, transformer, rlhf, rlvr, rag, multimodal, diffusion, safety]
updated: 2026-10-19
---

# Large Language Models: Computation from Language

**Speaker:** not named in the slides · **Date:** Dec 3, 2025 (from the filename) · **Raw:** `raw/LLM_Lecture_120325 - Google Slides.pdf` → `raw/md/LLM_Lecture_120325 - Google Slides.md`

## Summary

The most recent source, and a broad overview of LLMs as of late 2025. It covers the theory (the generative hypothesis, next-token prediction as a "master task"), the mechanics (tokens, embeddings, RoPE, de-embedding and sampling), training (pre-training → SFT → RLHF/RLAIF, then RLVR with GRPO à la DeepSeek-R1), use in practice (prompting, context length, RAG, chain-of-thought, function calling, agents, voice pipelines), multimodality (image patches, cross-attention, diffusion, flow matching), the ecosystem (proprietary vs. open, MoE, small clean-data models, tiny recursive reasoners) and risks (hallucination, jailbreaks, prompt injection, alignment).

## Key points

- **AI products are a cascade:** math → linear algebra → neural network → transformer → LLM → Q&A model → chatbot.
- **Generative hypothesis:** learning a language means modelling a distribution over strings; factor it autoregressively and train with log-loss. Next-word prediction is a "master task" (Karpathy 2016 LSTMs, GPT-2, BERT, ChatGPT/GPT-4). See [[language-models]].
- **Transformer:** the original was encoder–decoder for translation. LMs use only the decoder ("right side"). Multimodal models still use **cross-attention**. See [[attention-and-transformers]].
- **[[tokenization]]:** sub-word BPE, byte-level so any file round-trips, vocabularies of 30–60K (some 300K+).
- **[[positional-encoding|RoPE]]** (2021) is today's standard.
- **Output:** an $N\times d$ hidden state times a $d\times V$ de-embedding (often tied to the embedding) gives logits, then softmax, then sampling (greedy, temperature, beam, filtering).
- **Scale:** GPT-3 has 175B parameters (about 700 GB). Llama-2 was trained on 1T tokens, Qwen-2 on 7T. Perplexity numbers are compared across GPT-2, 3.5 and 4.
- **[[llm-training-pipeline]]:**
  1. Pre-train on a trillion-token corpus.
  2. SFT on dialogues and instructions.
  3. Preference tuning: RLHF with a reward model and PPO, or DPO, or RLAIF/Constitutional AI (Anthropic).
  4. **RLVR** for code, math and proofs needs no reward model. DeepSeek-R1 (Jan 2025) used GRPO.
  - Synthetic data, distillation, Tulu 3 open recipe, LLM-as-judge, benchmark gaming.
- **Scaling ceiling?** Thinking models (`<think>` tokens), test-time compute, routing; "ideas running on fumes".
- **[[llm-inference-and-applications]]:**
  - Prompt engineering. Context length (32K–200K) enabled by FlashAttention, Ring Attention, Dual Chunk Attention, PagedAttention and YaRN.
  - RAG with vector databases (Lewis 2020). Chain-of-thought (PaLM math 18% → 57%), Tree and Graph of Thoughts.
  - Toolformer, AutoGPT, function calling, "a new kind of modular programming", agentic AI, LangChain.
  - Voice: STT → LLM → TTS; Moshi.
- **[[diffusion-and-flow-models|Multimodal]]:**
  - Images as patch sequences; cross-attention for Whisper, captioning and RT-2.
  - Diffusion with VAE latents and classifier-free guidance (Ho & Salimans 2021); diffusion world models.
  - Continuous normalizing flows and flow matching (MovieGen, Voicebox).
  - Multimodal generation is "decoupling" from next-token prediction.
- **Ecosystem (Dec 2025):**
  - The best models are proprietary: Gemini 3 Pro, GPT-5.1, Claude Opus 4.5.
  - Open models: Kimi-K2 (1T total / 32B active), Qwen3, Llama 4. Mixture-of-Experts is everywhere.
  - Clean-data small models (Orca-2, FineWeb). Tiny recursive reasoners: HRM with 27M parameters gets 40.3% on ARC-AGI, TRM with 7M gets 45%.
- **[[llm-limitations-and-safety]]:**
  - Limits: hallucination, limited insight, cost, disembodiment, sycophancy.
  - LLMs vs. humans on pattern completion (Mitchell 2023: humans 91%, GPT-4 33%).
  - Attacks: jailbreaks, prompt injection, search-index poisoning.
  - Ethics, x-risk debate, superalignment.

## Concepts touched

[[large-language-models]] · [[language-models]] · [[attention-and-transformers]] · [[tokenization]] · [[positional-encoding]] · [[llm-training-pipeline]] · [[llm-inference-and-applications]] · [[llm-limitations-and-safety]] · [[diffusion-and-flow-models]] · [[vision-transformer]] · [[reinforcement-learning-basics]] · [[policy-gradients-and-actor-critic]]
