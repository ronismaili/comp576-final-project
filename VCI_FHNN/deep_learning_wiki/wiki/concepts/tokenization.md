---
title: Tokenization
type: concept
sources: [llm-lecture, lec10-rnn-language-models]
tags: [llm, tokens, bpe, context-length]
updated: 2026-10-19
---

# Tokenization

LLMs work on **tokens**, not words or characters. Tokens are sub-word units chosen to encode text efficiently. This is a compromise between the char-level and word-level models of Lec 10 ([[language-models]]).

## Key facts ([[llm-lecture]])
- Produced by algorithms such as **Byte-Pair Encoding (BPE)**, which repeatedly merges the most frequent adjacent pair *(algorithm background)*. WordPiece-style pieces carry a `##` continuation marker.
- Modern tokenizers are **byte-level**, so **any file can be regenerated exactly** from its tokens.
- Typical vocabulary: **30,000–60,000** tokens, chosen from the most common sequences. Some large models use **300,000+**. *Why?* Better multilingual coverage, shorter sequences (cheaper attention, more text per context), and more domain tokens for code and math *(answer background)*.
- Example: `In | _a | _hole | _in | _the | _ground | , | _there | _lived | _a | _hob | bit | .`
- Rule of thumb in the slides: 1 word ≈ 2–3 tokens (another slide: 1 token ≈ 2 words). The common English estimate is about 0.75 words per token *(background)*, so treat the slide numbers as rough.

## Why tokens matter
- **Context length** is counted in tokens. See [[llm-inference-and-applications]].
- **Embedding layer:** a dictionary from token id to a vector of dimension $d_{model}$. The output **de-embedding** ($d\times V$) is often the transpose of the embedding matrix ([[large-language-models]]).

## Tokenizing other modalities
- **Images:** a grid of **patches**, e.g. 16×16×4 = 1024 floats per patch, read left to right and top to bottom. *Why not 2-D position encodings?* (open question on the slide). See [[vision-transformer]].
- **Audio:** log-Mel spectrogram frames (Whisper), or RVQ-VAE codes (Moshi's Mimi).

## Related
[[language-models]] · [[word-embeddings]] · [[large-language-models]] · [[positional-encoding]] · [[vision-transformer]]

## Sources
[[llm-lecture]] · [[lec10-rnn-language-models]]
