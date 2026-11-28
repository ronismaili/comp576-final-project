---
title: Transfer Learning
type: concept
sources: [lec05-intro-to-convnets, lec01-intro-deep-learning, lec07-intro-to-transformers, llm-lecture]
tags: [transfer-learning, pretraining, fine-tuning]
updated: 2026-11-11
---

# Transfer Learning

**"First lesson" of training convnets (Lec 5):** don't train from scratch if you can avoid it. Start from a network pretrained on a big dataset and adapt it. Lec 1 credits transfer learning with pushing many vision benchmarks forward after AlexNet.

## Recipe *(slides are image-only; CS231n recipe is background)*

| Your data | Similar to pretraining data | Very different |
|---|---|---|
| **Small** | Freeze the backbone; train a linear classifier on top | Hard. Try a linear classifier on earlier-layer features |
| **Large** | Fine-tune the top layers (or all layers) | Fine-tune most or all layers |

Use a smaller learning rate when fine-tuning pretrained layers.

## Later forms of the same idea
- **Self-supervised pretraining, then fine-tuning:** masked autoencoders ([[autoencoders]], [[vision-transformer]]), BERT and GPT ([[large-language-models]]).
- **Zero-shot transfer** through language supervision: CLIP ([[vision-transformer]]).
- **Prompting and in-context learning:** GPT-3 "Language Models are Few-Shot Learners" ([[llm-inference-and-applications]]).
- **Image captioning** reuses a pretrained CNN as the visual encoder for an LSTM ([[lstm-and-gru]]).

## Related
[[training-practice]] · [[cnn-architectures]] · [[vision-transformer]] · [[llm-training-pipeline]] · [[link-prediction]] (self-supervised graph pretraining) · [[final-project]] (pretrain on unlabeled subjects, probe on 53)

## Sources
[[lec05-intro-to-convnets]] · [[lec01-intro-deep-learning]] · [[lec07-intro-to-transformers]] · [[llm-lecture]]
