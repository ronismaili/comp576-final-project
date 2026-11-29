---
title: CNN Architectures (LeNet → AlexNet → VGG → GoogLeNet → ResNet)
type: concept
sources: [lec06-species-of-convnets, lec01-intro-deep-learning, lec05-intro-to-convnets, lec07-intro-to-transformers]
tags: [cnn, architectures, imagenet]
updated: 2026-10-19
---

# CNN Architectures

The ImageNet-era lineage of classification convnets. Each step added one main idea: go deep on GPUs, use small filters, go wide with multi-scale branches, then add skip connections.

| Net | Year | Key idea(s) | Size |
|---|---|---|---|
| **LeNet** | 1989/98 | Conv + subsampling + FC; digit recognition | small |
| **AlexNet** | 2012 | Go deep on GPUs; ReLU; dropout; augmentation; Local Response Normalization | 5 conv + 3 FC, **60M** params; 2× GTX 580 |
| **VGG** | 2014 | Very deep, only **3×3** filters | VGG-16 **138M**, VGG-19 **144M** |
| **GoogLeNet (Inception)** | 2014 | **Wider**: parallel multi-scale branches; **1×1 conv** bottlenecks; auxiliary losses | (~7M *(background)*) |
| **ResNet** | 2015 | **Skip (residual) connections** | 50, 101 (and 152) layers |

## Why AlexNet happened
It came from the maturity of three things together: **large labelled datasets** (ImageNet, 1.2M images), **GPU computing**, and **better training methods** for deep nets.

## VGG: stack small filters
Two 3×3 conv layers have the same **5×5 receptive field** as one 5×5 layer. With $C$ channels they cost $2\cdot 9C^2=18C^2$ weights instead of $25C^2$, and they add an extra nonlinearity. Three 3×3 layers give a 7×7 field ($27C^2$ vs. $49C^2$) *(arithmetic is background)*.

## GoogLeNet: 1×1 convs
*Question:* what happens without the 1×1 convs? The parallel 3×3 and 5×5 branches over many channels would explode compute and parameters. 1×1 convs **reduce channel dimension** first.

## ResNet: skip connections
- Each block computes $x_{l+1}=x_l+F(x_l)$, so $x_L = x_l + \sum_{i=l}^{L-1}F(x_i)$.
- Then $\frac{\partial \mathcal E}{\partial x_l}=\frac{\partial\mathcal E}{\partial x_L}\Big(1+\frac{\partial}{\partial x_l}\sum F\Big)$. The **"1" term ensures the gradient isn't always zero** (He et al., "Identity Mappings in Deep Residual Networks", 2016).
- This avoids the [[backpropagation|vanishing gradients]] that occur "when gradients are only multiplied", so much deeper nets become trainable.
- Residual connections reappear in every Transformer block ([[attention-and-transformers]]).

## Beyond classification
[[segmentation-and-dense-prediction]] · [[siamese-networks-and-face-recognition]] · [[wavenet-and-dilated-convolution]] · [[vision-transformer]]

## Related
[[convolutional-layer]] · [[regularization]] · [[normalization]] · [[transfer-learning]] · [[visualizing-convnets]]

## Sources
[[lec06-species-of-convnets]] · [[lec01-intro-deep-learning]] · [[lec05-intro-to-convnets]] · [[lec07-intro-to-transformers]]
