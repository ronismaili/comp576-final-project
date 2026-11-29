---
title: "Lecture 10: RNN Language Models"
type: source
raw: raw/Lec-10.pdf
lecturer: Ankit B. Patel
tags: [language-model, char-rnn, word2vec, glove, embeddings]
updated: 2026-10-19
---

# Lecture 10: Recurrent Neural Network Language Models

**Lecturer:** Ankit B. Patel · **Raw:** `raw/Lec-10.pdf` → `raw/md/Lec-10.md` (the deck repeats several sections and has "extra slides")

## Summary

Language modelling as next-token prediction at two granularities. **Character-level** RNN LMs are compared with n-grams and shown to track long-range structure (Karpathy, Johnson, Li). **Word-level** LMs need word representations, which leads to GloVe and word2vec, including Goldberg & Levy's result that word2vec implicitly factorizes a **PMI** word-context matrix. The lecture ends with other "2vec" embeddings (Tweet2Vec, Gene2Vec, Doc2Vec).

## Key points

- **Char-level goal:** model $p(c_t \mid c_{<t})$. N-grams (unigram, bigram, …) are the baseline and are also used in protein sequencing and computational linguistics. RNNs remember for longer than n-grams. Character-aware neural LMs (Kim et al.). See [[language-models]].
- **Word-level goal:** model $p(w_t\mid w_{<t})$. Words are the minimal unit of meaning, one step up a hierarchical model.
- **[[word-embeddings]]:**
  - **GloVe** is an unsupervised method that captures semantic context (Socher).
  - **Word2vec** is a shallow two-layer network. Observed word-context pairs get similar embeddings and unobserved pairs are pushed apart.
  - **Goldberg & Levy (2014):** at the optimum, word2vec (SGNS) recovers a shifted PMI matrix, i.e. it is a low-rank factorization of a word-context association matrix.
  - Question posed: what will word2vec *not* capture well? (Word order, polysemy, rare words *(background)*.)
- **Word2vec with RNNs** (Mikolov, Yih, Zweig); word RNN on Shakespeare; gated word RNN (Miyamoto & Cho); mixing char and word level (Bojanowski, Joulin, Mikolov, i.e. fastText subwords *(background)*).
- **When is char-level better?** Rare and out-of-vocabulary words, morphology, noisy text such as tweets, and DNA *(answer is background)*.
- **"Benjamin":** an LSTM that wrote a sci-fi screenplay (*Sunspring*).
- **Other embeddings:** Tweet2Vec (character-level encoder for hashtags), Gene2Vec (word2vec struggles with long nucleotide sequences), Doc2Vec (sentences and paragraphs; used in litigation discovery and sentiment).

## Concepts touched

[[language-models]] · [[word-embeddings]] · [[recurrent-neural-networks]] · [[lstm-and-gru]] · [[tokenization]]
