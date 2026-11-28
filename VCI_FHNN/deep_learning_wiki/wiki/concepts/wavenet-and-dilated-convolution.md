---
title: WaveNet & Dilated Causal Convolution
type: concept
sources: [lec06-species-of-convnets, lec07-1-visualizing-convnets-and-rnns, lec08-gated-rnns]
tags: [audio, generative, autoregressive, convolution]
updated: 2026-10-19
---

# WaveNet & Dilated Causal Convolution

**WaveNet** (van den Oord et al., DeepMind 2016) is an autoregressive generative model of raw audio. It predicts each sample from all previous ones:
$$p(x)=\prod_t p(x_t\mid x_{t-1},\dots,x_1)$$
It can be **conditioned** on speaker identity, pitch or text to control what speech it generates. In subjective preference tests it beat earlier parametric and concatenative TTS systems.

## Causal convolution
The output at time $t$ depends only on inputs at times $\le t$, so the model can't "see the future". This is done by shifting or padding the kernel.

## Dilated convolution
- The kernel taps are spaced $d$ apart. Stacking layers with dilations 1, 2, 4, …, 512 makes the **receptive field grow exponentially** with depth, while parameters grow only linearly *(numbers background)*.
- **This is the key to WaveNet:** it gets long audio context without recurrence.
- Same principle as stacking small filters in VGG ([[cnn-architectures]]).

## Where it shows up in the course
- Lec 6, as a supervised/generative convnet "species".
- Lec 7-1 and Lec 8, in the list of sequence-model applications next to RNNs, because it solves the same next-sample prediction problem as an RNN [[language-models|language model]].

## Related
[[convolutional-layer]] · [[recurrent-neural-networks]] · [[language-models]] · [[attention-and-transformers]] (another non-recurrent sequence model; causal masking plays the same role)

## Sources
[[lec06-species-of-convnets]] · [[lec07-1-visualizing-convnets-and-rnns]] · [[lec08-gated-rnns]]
