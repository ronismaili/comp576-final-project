---
title: Word Embeddings (word2vec, GloVe, PMI, *2vec)
type: concept
sources: [lec10-rnn-language-models, llm-lecture]
tags: [embeddings, word2vec, glove, nlp]
updated: 2026-11-11
---

# Word Embeddings

Dense vectors for words, learned **without supervision** from co-occurrence, so that words used in similar contexts get similar vectors (the distributional hypothesis). They give word-level [[language-models]] semantic input features. In modern LLMs the **embedding layer** is the learned token → vector dictionary ([[large-language-models]]).

## Word2vec (Mikolov et al. 2013)
- A **shallow, two-layer neural network** that produces a vector space for words.
- Skip-gram with negative sampling: training makes **observed word-context pairs have similar embeddings while scattering unobserved pairs**.
- Objective (Goldberg & Levy 2014): model the probability that a (word, context) pair came from the document, $\sigma(\vec w\cdot\vec c)$. Maximize it for real pairs and minimize it for $k$ sampled negatives:
$$\sum_{(w,c)}\log\sigma(\vec w\cdot\vec c)+k\,\mathbb E_{c_N}\log\sigma(-\vec w\cdot\vec c_N)$$

### Word2vec is implicit matrix factorization (Levy & Goldberg)
At the optimum, $\vec w\cdot\vec c=\mathrm{PMI}(w,c)-\log k$, where $\mathrm{PMI}(w,c)=\log\frac{p(w,c)}{p(w)p(c)}$. So word2vec amounts to:
1. building a **word-context association matrix** (shifted PMI), and
2. taking a **low-rank decomposition** of it.

*Question (Lec 10):* what will word2vec **not** capture well, given this? *(background answer)*
- **Word order and syntax** (it's a bag of contexts within a window).
- **Polysemy:** one vector per word mixes "bank" (river) and "bank" (finance).
- **Rare words**, which have noisy PMI.
- Antonyms appear in similar contexts, so they end up close.

Fixes: contextual embeddings from RNNs and Transformers (ELMo/BERT), and subword models (fastText).

## GloVe (Pennington, Socher, Manning 2014)
- **Global Vectors**: an unsupervised method that captures semantic context.
- *Question:* main difference from word2vec? **GloVe explicitly factorizes global co-occurrence counts** with a weighted least-squares loss on $\log X_{ij}$. **Word2vec is a local, predictive, window-based SGD method.** Levy & Goldberg show the two are closely related *(answer background)*.

## Combining with RNNs
- Word2vec vectors as RNN inputs (Mikolov, Yih, Zweig 2013: linguistic regularities like king − man + woman ≈ queen *(background)*).
- Char + word hybrids (Bojanowski, Joulin, Mikolov: subword information).

## Other "*2vec" embeddings
- **Tweet2Vec** (Dhingra et al.): character-level bi-GRU encoder for noisy tweets; predicts hashtags.
- **Gene2Vec:** word2vec does badly on long nucleotide sequences, where short k-mers like AAAGTT are very common. Its embeddings show structure such as hydrophobic amino acids clustering.
- **Doc2Vec:** word2vec at sentence and paragraph scale. Used for litigation discovery (CS Disco) and sentiment classification of movie reviews.

## Related
[[language-models]] · [[tokenization]] · [[large-language-models]] · [[siamese-networks-and-face-recognition]] (similarity embeddings) · [[hyperbolic-geometry]] (Poincaré embeddings of hierarchies) · [[link-prediction]] (negative sampling on graphs)

## Sources
[[lec10-rnn-language-models]] · [[llm-lecture]]
