---
title: Segmentation & Dense Prediction (FCN, U-Net, DPT, Stereo)
type: concept
sources: [lec06-species-of-convnets, lec07-intro-to-transformers]
tags: [segmentation, dense-prediction, medical-imaging, depth]
updated: 2026-10-19
---

# Segmentation & Dense Prediction

Tasks that predict a label or value **for every pixel**: semantic segmentation, depth and disparity. *Question from Lec 6:* how should the output layer differ from a recognition model? It isn't a single 1-D vector. It is a spatial map with a class distribution at each pixel.

## Fully Convolutional Networks (Long, Shelhamer, Darrell 2015)
*(The slide credits "Yann LeCun"; the FCN paper's third author is Trevor Darrell (background).)*
- Replace the FC layers with convolutions so the network outputs a coarse score map for an input of any size.
- *Why not just upsample the last layer?* It is **very low-resolution**. FCN fuses upsampled deep predictions with **skip connections from shallower, higher-res layers** (FCN-32s/16s/8s *(background)*).

## U-Net (Ronneberger et al. 2015)
- Symmetric encoder–decoder with skip connections at every scale. Won the **ISBI 2015** cell-tracking challenge on neuronal EM stacks.
- **Encoder** features hold high-res structure (edges, corners). **Decoder** features hold high-level object concepts. The skips combine both.
- Medical imaging: convnets for **brain-tumour segmentation** placed top 4 in BRATS 2015.

## Stereo matching (Žbontar & LeCun)
For each patch in the left image, find it in the right image. The pixel displacement (**disparity**) gives **depth**. A siamese-style convnet scores how well patches match. See [[siamese-networks-and-face-recognition]].

## Dense Prediction Transformer (Ranftl et al. 2021)
- A ViT backbone. Tokens from several transformer stages are reassembled into image-like feature maps at multiple resolutions and fused by a convolutional decoder.
- Trained with supervision for **monocular depth**, and it also works for segmentation. See [[vision-transformer]].

## Related
[[convolutional-layer]] · [[cnn-architectures]] · [[vision-transformer]] · [[autoencoders]] (encoder–decoder shape)

## Sources
[[lec06-species-of-convnets]] · [[lec07-intro-to-transformers]]
