---
title: LLM Training Pipeline (Pre-training, SFT, RLHF, RLVR)
type: concept
sources: [llm-lecture, lec11-deep-reinforcement-learning]
tags: [llm, rlhf, rlvr, dpo, synthetic-data, post-training]
updated: 2026-10-19
---

# LLM Training Pipeline

There are three phases for training a chatbot, plus a fourth that took off in 2025. The [[llm-lecture]] argues that **post-training is where future gains will come from**.

| Phase | What | Data |
|---|---|---|
| 1. **Pre-training** | Next-word prediction | Trillion-token web/books/code corpus; billion-parameter model |
| 2. **Supervised fine-tuning (SFT)** | Imitate example dialogues and instructions | Curated demonstrations |
| 3. **Preference tuning (RLHF)** | Model generates candidates → humans rank them → train a **reward model** → optimize the LLM against it | Human comparisons |
| 4. **RL with verifiable rewards (RLVR)** | Policy gradient directly on a computed reward | Code tests, math answers, proofs |

## RLHF in detail
- Train a **reward model** $R(x)$ on human judgements.
- Then **differentiate through the reward model** to train the LLM. This is usually done with **PPO** (proximal policy optimization).
- **DPO** (Direct Preference Optimization; Rafailov 2023, Ivison 2023) optimizes directly on preference pairs, with no separate reward model or RL loop.
- **RLAIF:** AI feedback instead of human feedback, e.g. **Constitutional AI** (Anthropic / Claude). There's a broad trend toward synthetic tuning data.
- **AI safety and toxicity management** are introduced at this layer.

## RLVR (RL with verifiable rewards)
- If the reward can be **computed**, you don't need a reward model: software code (run the tests), mathematics (check the answer), theorem proving (proof checker).
- Train the LLM directly with **policy gradients** ([[policy-gradients-and-actor-critic]]).
- **DeepSeek-R1** (Jan 2025) was the first open-source "reasoning" model, built on RLVR with **GRPO** (group-relative policy optimization).
- RLVR trains today's best **coding models** (Claude Code, GPT Codex, Kimi-K2 code). Senior engineers now use coding LLMs heavily.

## Synthetic data and data quality
- At 5–10T tokens, LLMs are limited by public data. There is a growing consensus that **data quality is key**: raw web crawl is garbage in, garbage out.
- Stopgaps for improving reasoning:
  - LLM-as-judge instead of human preferences
  - **distillation** (small LLMs copy big ones)
  - code generation + test by execution
  - LLMs that clean and select training data (see the Llama-3.1 and Qwen-2 reports)
- Is the whole corpus of human knowledge not enough? Or does this show the limit of calling interpolation over training data "intelligence"?

## Open recipes
**Tülu 3** (Allen AI, Dec 2024; arXiv 2411.15124) shows how complex a modern post-training recipe is. Allen AI is one of the few labs releasing **datasets, evaluation methodology, weights and full methods**. See Nathan Lambert's *Interconnects*.

## Evaluation
- **Benchmarks** (from Orca 2):
  - reasoning: AGIEval, DROP, CRASS, RACE, BBH, GSM8K
  - knowledge: MMLU, ARC
  - completion: HellaSwag, LAMBADA
  - multi-turn: MT-Bench
  - grounding and summarization: ACI-Bench, MS-MARCO, QMSum
  - safety: ToxiGen, HHH, TruthfulQA
- **LLM-as-judge** (Zheng 2023).
- Caveats: tasks that imply intelligence in humans may not imply it in machines, and **any long-used benchmark will eventually be gamed**.

## Connection to the RL lecture
RLHF and RLVR are policy-gradient RL ([[reinforcement-learning-basics]]) where the "environment" is a reward model or a verifier and the "policy" is the LLM.

## Related
[[large-language-models]] · [[policy-gradients-and-actor-critic]] · [[reinforcement-learning-basics]] · [[llm-limitations-and-safety]] · [[transfer-learning]]

## Sources
[[llm-lecture]] · [[lec11-deep-reinforcement-learning]]
