---
title: Using LLMs (Prompting, Context, RAG, CoT, Tools, Agents)
type: concept
sources: [llm-lecture]
tags: [llm, prompting, rag, chain-of-thought, agents, context-length]
updated: 2026-10-19
---

# Using LLMs in Practice

LLMs solve tasks by **extending a sequence one token at a time**. A free-form text **prompt** says what to do ("translate this…"), and the sequence continues (prompt → response → input → response …) until the **context length** runs out. This turns QA, translation, summarization and code generation into one interface.

## Prompt engineering
The craft of wording a prompt so the model responds well. You can provide thousands of words of instructions plus user statements (the slide's example is GPT-4 writing SQL).

## Context length
- The longest span of tokens the model can consider, limited by attention cost ([[attention-and-transformers]]).
- Slide figures: serious models start at 32,768 tokens; the longest commercial windows were 200K (Anthropic/Claude) and 128K (OpenAI). The numbers date from an older version of the slide.
- It "(used to) really matter": it caps how much text you can summarize, search or translate at once. About 500 tokens per page means 4K tokens ≈ 8 pages and 32K ≈ 65 pages.
- **Long-context methods:**
  - **FlashAttention** (Dao 2022/23): IO-aware kernels that keep data in fast memory and minimize memory traffic. It gives a 10×+ longer context; a 7B model on one H100 goes 1K → 8K → 64K (sparse).
  - **Ring Attention** (Liu 2023): devices "take turns" over a distributed ring.
  - **Dual Chunk Attention** (An 2024): independent chunks.
  - **PagedAttention** (Kwon 2023, vLLM): KV-cache paging *(background detail)*.
  - **YaRN** (Peng 2023): extends context after training by changing RoPE ([[positional-encoding]]).
  - Vector-index tricks (PQ-IVF, HNSW): lossy.

## Retrieval-Augmented Generation (RAG) (Lewis et al. 2020)
For when you need more than fits in context (the whole US legal code, all SEC filings):
1. Embed documents as vectors in a **vector database** ("AI search"), which can search billions of vectors.
2. Embed the query and retrieve the nearest documents. The database doesn't have to be a vector DB (SQL works), and the embedding model can be a cheaper one.
3. Prompt: *"Here is some information: ⟨docs⟩. Given only this information, respond to: ⟨query⟩."*

**Useful for:** limiting hallucinations, bringing in large bodies of information, managing context length, and building generative pipelines.

## Chain-of-Thought (Wei et al. 2022)
- LLMs make mistakes on multi-step reasoning. **Showing worked reasoning** in the prompt helps: PaLM went from **18% → 57%** on math word problems.
- "Let's think step by step" (Kojima 2022). A recipe: state the goal → list steps → do each step → answer.
- Extensions: **Tree of Thoughts** (Yao 2023) and **Graph of Thoughts** (Besta 2023).
- Today's **thinking models** gate their output behind `<think>` tokens. But probabilistic errors accumulate, which limits very long thinking ([[llm-limitations-and-safety]]).

## Tools, function calling and agents
- **Toolformer** (Schick 2023): LLMs learn to call third-party APIs (e.g. SQL) when needed.
- **AutoGPT:** agents that loop through thought → plan → critique → next step.
- **Function calls:** the model emits `send_email()`, `schedule_meeting()` and so on, which the application executes.
- **"A new kind of modular programming":** direct completion, RAG search, function calls, image/code generation and image prompting become modules wired together into a **chain** (LangChain). This is **agentic AI**: software only partly made of traditional code, with natural-language I/O.

## Voice
Speech-to-text (Whisper, cloud services, Picovoice) → chat LLM → text-to-speech (ElevenLabs, Rime, Play.ht). End-to-end audio models like **Moshi** (Kyutai) combine an RVQ-VAE tokenizer (Mimi) with a small LM (Helium); the hard part is conversational timing.

## Related
[[large-language-models]] · [[llm-training-pipeline]] · [[llm-limitations-and-safety]] · [[attention-and-transformers]] · [[word-embeddings]] (embedding-based retrieval)

## Sources
[[llm-lecture]]
