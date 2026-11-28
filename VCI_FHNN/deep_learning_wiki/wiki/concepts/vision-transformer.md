---
title: Vision Transformers (ViT, DPT, MAE, CLIP)
type: concept
sources: [lec07-intro-to-transformers, llm-lecture, lec06-species-of-convnets]
tags: [vit, vision, self-supervised, clip, multimodal]
updated: 2026-10-19
---

# Vision Transformers

How do we use transformers for vision? **What are the sequence elements?**

## Why not pixels?
- A 224×224 ImageNet image would be a sequence of about **50K** pixels. It is worse for high-res images and video.
- Attention compute is **quadratic in sequence length**, and memory use is huge.
- **Answer: use patches.**

## ViT (Dosovitskiy et al. 2020/21)
1. Split the image into fixed-size patches (16×16 *(background)*).
2. Flatten each patch and **linearly project** it to $D$ dimensions (patch embedding).
3. Prepend a learnable **[CLS] token** and add [[positional-encoding|position embeddings]].
4. Run a standard **Transformer encoder** ([[attention-and-transformers]]). **No conv layers.**
5. **Classification:** read the [CLS] output embedding.

ViTs need large datasets or strong augmentation, because they lack the CNN's built-in locality bias *(background; compare Lec 7's note that CNNs are "great for small datasets")*.

## Dense prediction: DPT (Ranftl et al. 2021)
- *How do we get segmentation or depth maps out of a ViT?* Reassemble tokens from several transformer stages into image-like feature maps at multiple resolutions, then fuse them with a convolutional decoder.
- Trained with supervision for depth, and works for other dense tasks too. See [[segmentation-and-dense-prediction]].

## Self-supervised: Masked Autoencoders (He et al. 2021)
- The ViT encoder processes **only visible patches** (no mask tokens). A series of lightweight transformer blocks forms the decoder, which **processes the mask tokens too** and reconstructs pixels.
- With strong regularization and a good training recipe, MAE pre-trained on ImageNet-1k gives high fine-tuned ImageNet accuracy. See [[autoencoders]].

## Language supervision: CLIP (Radford et al. 2021)
- Trained on a **proprietary set of 400M image–caption pairs**.
- **Image encoder: ViT**, plus a text transformer.
- **Contrastive loss:** matching (image, text) pairs in a batch are pulled together and the rest pushed apart, like the two-tower setup in [[siamese-networks-and-face-recognition]].
- Gives decent **zero-shot classification** (embed "a photo of a {class}" prompts and pick the nearest) and **cross-modal retrieval** in both directions.

## In multimodal LLMs ([[llm-lecture]])
- Images are tokenized as patch sequences (e.g. 16×16×4 = 1024 floats per patch, left→right, top→bottom) and fused with text by self- or cross-attention.
- Open vision-language models: Qwen3-VL, Kimi-VL, Llama 3.2-Vision.

## Related
[[attention-and-transformers]] · [[autoencoders]] · [[segmentation-and-dense-prediction]] · [[tokenization]] · [[transfer-learning]] · [[cnn-architectures]]

## Sources
[[lec07-intro-to-transformers]] · [[llm-lecture]] · [[lec06-species-of-convnets]]
