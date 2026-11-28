---
title: Timeline of Ideas
type: overview
sources: [vci-meg-report-draft, net-sci-pd-eeg-fhnn, lec02-history-of-neural-networks, lec03-neural-networks-and-backprop, lec05-intro-to-convnets, lec06-species-of-convnets, lec07-intro-to-transformers, lec10-rnn-language-models, lec11-deep-reinforcement-learning, nn-as-splines, llm-lecture]
updated: 2026-11-11
---

# Timeline of Ideas

Dates are as given on the slides. Where a slide date differs from the usual citation, the note says so.

| Year | Event | Page |
|---|---|---|
| 1943 | McCulloch & Pitts threshold neurons; Boolean universality | [[early-neuron-models]] |
| 1949 | Hebb's postulate *(year background)* | [[early-neuron-models]] |
| 1957 | Rosenblatt's perceptron, the first NN with a learning algorithm | [[early-neuron-models]] |
| 1960–61 | Kelley, Bryson: backprop in control theory via dynamic programming | [[backpropagation]] |
| 1962 | Dreyfus: chain-rule derivation. Hubel & Wiesel: simple/complex cells in V1 | [[backpropagation]] · [[convolutional-layer]] |
| 1969 | Minsky & Papert: perceptrons can't do XOR | [[early-neuron-models]] |
| 1970 | Linnainmaa: general automatic differentiation | [[backpropagation]] |
| 1974 | Werbos brings backprop to neural networks | [[backpropagation]] |
| 1979–80 | Fukushima's Neocognitron | [[convolutional-layer]] |
| 1982 | Hopfield networks *(year background)* | [[hopfield-networks]] |
| 1986 | Rumelhart, Hinton & Williams: backprop learns hidden representations | [[backpropagation]] |
| 1989 | LeCun: convnets for US Post Office digits. Cybenko: universal approximation | [[convolutional-layer]] · [[universal-approximation]] |
| 1991 | Hornik: universality comes from the architecture | [[universal-approximation]] |
| 1992 / 1997 | Hochreiter & Schmidhuber LSTM (slide: 1992; canonical paper 1997) | [[lstm-and-gru]] |
| 1999 | Riesenhuber & Poggio: HMAX | [[convolutional-layer]] |
| 2002 | AAL atlas (Tzourio-Mazoyer et al.): the 90-ROI parcellation used in the project | [[meg-functional-connectivity]] |
| 2006 | GPUs first used for DL | [[lec02-history-of-neural-networks]] |
| 2010 | Glorot & Bengio (Xavier init) | [[weight-initialization]] |
| 2011 | ImageNet dataset (slide date) | [[cnn-architectures]] |
| 2011 | Buldú et al.: functional network reorganization in MCI (MEG) | [[brain-network-graph-metrics]] |
| 2011 | Yeo et al.: 7-network cortical parcellation (labels used with Schaefer-100). Brainstorm toolbox paper (Tadel, Baillet, Mosher, Pantazis, Leahy) | [[meg-functional-connectivity]] |
| 2012 | **AlexNet** wins ImageNet | [[cnn-architectures]] |
| 2013 | word2vec. Pascanu: gradient clipping. DQN on Atari (arXiv) | [[word-embeddings]] · [[recurrent-neural-networks]] · [[deep-q-networks]] |
| 2014 | Attention for MT. VGG, GoogLeNet. GloVe. DeepFace. GRU. Deconvnet visualizations. GANs. VAEs | [[attention-and-transformers]] · [[cnn-architectures]] · [[word-embeddings]] |
| 2014 | López et al.: PLV alpha hypersynchronization in progressive MCI (MEG) | [[meg-functional-connectivity]] |
| 2015 | ResNet, He init, BatchNorm, FCN, U-Net, FaceNet, style transfer, DeepDream | [[cnn-architectures]] · [[segmentation-and-dense-prediction]] · [[visualizing-convnets]] |
| 2015 | Yu et al.: small-world fMRI networks in subcortical vascular cognitive impairment ([[yu-2015-svci-fmri-small-world]]) | [[brain-network-graph-metrics]] |
| 2016 | Self-attention in MT. AlphaGo beats Fan Hui and Lee Sedol. WaveNet. A3C. NAS. UNREAL. Layer norm. Google NMT | [[deep-rl-applications]] · [[wavenet-and-dilated-convolution]] · [[normalization]] |
| 2017 | **"Attention Is All You Need"** (Transformer). Mixture-of-Experts layer. Pix2Pix/CycleGAN. GCN; Poincaré embeddings; BrainNetCNN *(background)* | [[attention-and-transformers]] · [[generative-adversarial-networks]] · [[graph-neural-networks]] · [[hyperbolic-geometry]] |
| 2018 | BERT, GPT-1. Neural Tangent Kernel. Hyperbolic neural networks (Ganea) *(background)* | [[attention-and-transformers]] · [[implicit-regularization]] · [[hyperbolic-neural-networks]] |
| 2019 | Double descent. T5. GPT-2 (slide says 2018). HGCN *(background)* | [[implicit-regularization]] · [[language-models]] · [[hyperbolic-neural-networks]] |
| 2020 | ViT. GPT-3 (175B). RAG. The NN-as-Splines talk (Nov 4). Marsh et al. (PNAS): minor stroke as a network-level dysexecutive syndrome | [[vision-transformer]] · [[large-language-models]] · [[nn-as-splines]] · [[final-project]] |
| 2021 | RoPE. CLIP. DPT. MAE. Classifier-free guidance. Xu et al.: MG2G Gaussian embeddings of MEG networks for MCI → AD ([[xu-2021-mg2g-meg-ad]]) | [[positional-encoding]] · [[vision-transformer]] · [[diffusion-and-flow-models]] · [[link-prediction]] |
| 2022 | ChatGPT. Chain-of-thought. FlashAttention | [[large-language-models]] · [[llm-inference-and-applications]] |
| 2023 | GPT-4. DPO. Toolformer. Flow matching. Tree/Graph of Thoughts | [[llm-training-pipeline]] · [[llm-inference-and-applications]] |
| 2021–22 | Fully hyperbolic NNs / Lorentz linear layer (Chen et al.) *(background)* | [[hyperbolic-neural-networks]] |
| 2024 | Qwen-2 (7T tokens). Moshi. MovieGen. Tülu 3. Baker et al.: hyperbolic MEG embedding for subjective cognitive decline ([[baker-2024-hyperbolic-meg-scd]]) | [[large-language-models]] · [[diffusion-and-flow-models]] · [[llm-training-pipeline]] · [[hyperbolic-geometry]] |
| 2025 | DeepSeek-R1 (RLVR/GRPO). HRM/TRM tiny reasoners. Gemini 3 Pro, GPT-5.1, Claude Opus 4.5. The LLM lecture (Dec 3). Ramirez et al.: FHNN for MEG aging trajectories ([[ramirez-2025-fhnn-aging]]) | [[llm-training-pipeline]] · [[large-language-models]] · [[llm-lecture]] · [[hyperbolic-neural-networks]] |
| 2025 | Net-sci project: FHNN on open PD hdEEG (OpenNeuro ds004584, released 2023); Jensen et al. "connectivity crisis" in M/EEG (Sept) | [[net-sci-pd-eeg-fhnn]] |
| 2026 | VCI MEG interim report draft and Aazhang group-meeting talk (Aug) | [[vci-meg-report-draft]] · [[vci-aazhang-talk-slides]] |
