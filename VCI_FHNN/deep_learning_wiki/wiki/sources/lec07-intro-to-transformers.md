---
title: "Lecture 7: Introduction to Transformers"
type: source
raw: raw/Lec-07_intro2transformer.pdf
lecturer: Salman S. Khan
tags: [attention, transformer, vit, bert, clip, mae]
updated: 2026-10-19
---

# Lecture 7: Introduction to Transformers

**Lecturer:** Salman S. Khan · **Raw:** `raw/Lec-07_intro2transformer.pdf` → `raw/md/Lec-07_intro2transformer.md` · Attention slides credited to Justin Johnson.

## Summary

The lecture motivates attention from CNN weaknesses. Local connectivity aggregates global context slowly, and convnets handle sequences poorly. Big kernels or a full MLP over the image would be too expensive (a single dense layer on a 1 MP image needs about $10^{12}$ parameters). **Attention** is a global but *selective* operation. The lecture builds the self-attention layer, notes its permutation equivariance and the need for positional encodings, assembles the Transformer, and then covers BERT/GPT pre-training and vision transformers (ViT, DPT, MAE, CLIP).

## Key points

- **Attention history:** 2014 machine translation → 2015 captioning and grounding → 2016 self-attention in MT → 2017 "Attention Is All You Need" → 2018 BERT and GPT-1 → 2020 ViT.
- **Query, key and value** are borrowed from information retrieval. The core operation is **scaled dot-product attention**. See [[attention-and-transformers]].
- **Self-attention** is the building block. Problem: shuffling the input just shuffles the output (permutation equivariance), so order is lost. Fix: [[positional-encoding]] (unique per position, bounded; sinusoidal with different formulas for even and odd dimensions).
- **Multi-head attention:** each head works on a $D/h$-dimensional slice.
- **Transformer** (Vaswani et al., NeurIPS 2017): attention only, no conv or recurrence. Residual connections ("remember me?" points back to ResNet) and **LayerNorm** ([[normalization]]).
- **Pre-training:** BERT (Devlin 2018), T5 (Raffel 2019), GPT-3 few-shot learning (Brown 2020). See [[large-language-models]].
- **[[vision-transformer|Vision Transformers]]:** pixels as tokens give about 50K tokens for 224×224, and attention is quadratic, so use **patches**. ViT has no conv layers and classifies via the [CLS] token. **DPT** (Ranftl 2021) does dense prediction (depth, segmentation). **MAE** (He 2021): the encoder sees only visible patches; the decoder processes mask tokens. **CLIP** (Radford 2021): 400M image-caption pairs, a ViT image encoder and a contrastive loss, which allows zero-shot classification and cross-modal retrieval.

## Concepts touched

[[attention-and-transformers]] · [[positional-encoding]] · [[normalization]] · [[large-language-models]] · [[vision-transformer]] · [[autoencoders]] · [[segmentation-and-dense-prediction]]
