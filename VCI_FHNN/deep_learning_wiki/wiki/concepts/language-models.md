---
title: Language Models (n-grams → char/word RNNs → next-token prediction)
type: concept
sources: [lec10-rnn-language-models, lec07-1-visualizing-convnets-and-rnns, lec01-intro-deep-learning, llm-lecture]
tags: [language-model, char-rnn, n-gram, perplexity]
updated: 2026-10-19
---

# Language Models

A **language model** assigns probabilities to sequences by factoring them autoregressively:
$$p(x_1,\dots,x_T)=\prod_{t=1}^T p(x_t\mid x_{<t})$$
It is trained to maximize log-likelihood (cross-entropy on the next token). The course follows this idea from n-grams, through RNN LMs (Lec 10), to Transformer LLMs ([[llm-lecture]]).

## Generative hypothesis ([[llm-lecture]])
"To learn a language is to model a probability distribution that places probability one on the set of strings belonging to the language, so that one can generate strings by sampling." Decompose with the chain rule (the slide says "Bayes' rule"), parameterize per token, and train with log-loss.

## Next-token prediction as a "master task"
Predicting the next word well effectively requires natural-language understanding, which is often called **AI-complete**. Evidence:
- **Karpathy (2015/16):** LSTM LMs write poetry, code and LaTeX papers.
- **GPT-2 (Radford):** zero-shot translation, QA and summarization.
- **BERT (Devlin 2018):** masked "fill-in-the-blank" LMs solve reasoning tasks.
- **ChatGPT / GPT-4:** open QA, bar exam, code, tool calls, image understanding.

Many tasks can be posed as completion: "What is the capital of Hawaii? ___", "'The dog' translates to French as ___".

## Character-level LMs (Lec 10)
- Model $p(c_t\mid c_{<t})$.
- **Baseline: n-grams**, which count character groups of length $n$ (unigram, bigram, …). Also useful in protein sequencing and computational linguistics.
- **RNNs beat n-grams** because they remember over longer spans (Karpathy, Johnson, Li, "Visualizing and Understanding Recurrent Networks").
- **"The Unreasonable Effectiveness of RNNs" (Karpathy):**
  - Trained on *War and Peace*, samples improve from noise (iteration 100) to words (300) to plausible prose (2000).
  - Also generates Shakespeare, Wikipedia markup, Linux source and algebraic-topology LaTeX ([[lec01-intro-deep-learning]]).
  - **Individual neurons are interpretable**: some track quotes, line length or indentation.
- **Character-aware neural LMs** (Kim, Jernite, Sontag, Rush 2016): a char-CNN feeds a word-level LSTM.

## Word-level LMs
- Model $p(w_t\mid w_{<t})$. Words are the minimal unit of meaning, "another step to a hierarchical model".
- They need [[word-embeddings]] (word2vec, GloVe). Examples: word RNN on Shakespeare, gated word RNN (Miyamoto & Cho), char+word hybrids (Bojanowski, Joulin, Mikolov).

### Char vs. word level

| | Character-level | Word-level |
|---|---|---|
| Vocabulary | tiny | large; out-of-vocabulary problem |
| Sequence length | long | short |
| Strengths | rare words, morphology, typos, tweets, DNA | semantics per token, efficiency |

Modern LLMs sit in between with **sub-word tokens** ([[tokenization]]).

## Measuring LMs: perplexity
$\text{PPL}=\exp\big(-\frac1T\sum_t\log p(x_t\mid x_{<t})\big)$ *(definition background)*. The [[llm-lecture]] glosses it as "the odds of getting the next word right": lower is better. It compares GPT-2, GPT-3.5 and GPT-4 on Common Crawl and WikiText-103, with GPT-4 lowest.

## Decoding
Greedy, temperature sampling, beam search and token filtering. See [[large-language-models]].

## Related
[[recurrent-neural-networks]] · [[lstm-and-gru]] · [[word-embeddings]] · [[tokenization]] · [[large-language-models]] · [[wavenet-and-dilated-convolution]] (same autoregressive factorization, for audio)

## Sources
[[lec10-rnn-language-models]] · [[lec07-1-visualizing-convnets-and-rnns]] · [[lec01-intro-deep-learning]] · [[llm-lecture]]
