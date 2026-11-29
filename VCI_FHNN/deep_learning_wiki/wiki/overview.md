---
title: Course Overview & Reading Path
type: overview
sources: [lec01-intro-deep-learning, lec02-history-of-neural-networks, lec03-neural-networks-and-backprop, lec05-intro-to-convnets, lec06-species-of-convnets, lec07-intro-to-transformers, lec07-1-visualizing-convnets-and-rnns, lec08-gated-rnns, lec10-rnn-language-models, lec11-deep-reinforcement-learning, nn-as-splines, llm-lecture]
updated: 2026-11-11
---

# ELEC/COMP 576: Course Overview

**Course:** Introduction to Deep Machine Learning, Rice University (elec576.rice.edu). **Mission (Lec 1):** "jumpstart your ability to use Deep Learning in your research, and provide a glimpse of what's going on inside the black box." Less theory, more doing, with a theory finale.

**Lecturers in this collection:**
- **Ankit B. Patel** (Baylor College of Medicine Neuroscience + Rice ECE): Fall 2020 decks.
- **Salman S. Khan** (Rice ECE): newer CNN/Transformer decks, which cite 2022 work.
- An unnamed guest for the **LLM** lecture (Dec 2025).

## The story in one paragraph
Perception is hard because of [[nuisance-variation-and-disentangling|nuisance variation]], and the brain handles it with a deep hierarchy that alternates selectivity and invariance. Early models ([[early-neuron-models]]) could *express* a lot but not *learn* it, until [[backpropagation]] and [[gradient-descent-and-optimizers|SGD]] made multi-layer nets trainable. Adding brain-inspired weight sharing gives [[convolutional-layer|convnets]], which won ImageNet in 2012 once GPUs and data arrived ([[cnn-architectures]]). Making deep nets train reliably took a toolbox: [[weight-initialization]], [[normalization]], [[regularization]], [[transfer-learning]]. For sequences, [[recurrent-neural-networks]] and gated [[lstm-and-gru|LSTMs/GRUs]] powered [[language-models]] and [[word-embeddings]]. Attention then replaced recurrence in the [[attention-and-transformers|Transformer]], which now drives vision ([[vision-transformer]]) and [[large-language-models]]. Those are post-trained with [[reinforcement-learning-basics|RL]] ([[llm-training-pipeline]]). Generative modelling moved through [[autoencoders]] → [[variational-autoencoder|VAEs]] → [[generative-adversarial-networks|GANs]] → [[diffusion-and-flow-models|diffusion and flows]]. Throughout, the course asks *why* any of this works ([[neural-nets-as-splines]], [[implicit-regularization]]).

## Suggested reading path
1. **Why and where from:** [[lec01-intro-deep-learning]] → [[lec02-history-of-neural-networks]] → [[nuisance-variation-and-disentangling]] → [[early-neuron-models]]
2. **Core machinery:** [[lec03-neural-networks-and-backprop]] → [[neural-network-basics]] → [[universal-approximation]] → [[backpropagation]] → [[gradient-descent-and-optimizers]]
3. **Convnets and training:** [[lec05-intro-to-convnets]] → [[convolutional-layer]] → [[activation-functions]] → [[weight-initialization]] → [[normalization]] → [[regularization]] → [[training-practice]]
4. **Convnet families and generative models:** [[lec06-species-of-convnets]] → [[cnn-architectures]] → [[segmentation-and-dense-prediction]] → [[autoencoders]] → [[variational-autoencoder]] → [[generative-adversarial-networks]]
5. **Interpretability:** [[visualizing-convnets]]
6. **Sequences:** [[lec07-1-visualizing-convnets-and-rnns]] → [[lec08-gated-rnns]] → [[recurrent-neural-networks]] → [[lstm-and-gru]] → [[lec10-rnn-language-models]] → [[language-models]] → [[word-embeddings]]
7. **Transformers:** [[lec07-intro-to-transformers]] → [[attention-and-transformers]] → [[positional-encoding]] → [[vision-transformer]]
8. **RL:** [[lec11-deep-reinforcement-learning]] → [[reinforcement-learning-basics]] → [[deep-q-networks]] → [[policy-gradients-and-actor-critic]] → [[deep-rl-applications]]
9. **Theory:** [[nn-as-splines]] → [[neural-nets-as-splines]] → [[implicit-regularization]]
10. **LLMs today:** [[llm-lecture]] → [[tokenization]] → [[large-language-models]] → [[llm-training-pipeline]] → [[llm-inference-and-applications]] → [[diffusion-and-flow-models]] → [[llm-limitations-and-safety]]

## Final project
The course final project uses a research dataset: resting-state MEG brain networks from the VCI minor-stroke cohort. Start at [[final-project]], then read [[meg-functional-connectivity]] → [[brain-network-graph-metrics]] → [[graph-neural-networks]] → [[hyperbolic-geometry]] → [[hyperbolic-neural-networks]] → [[link-prediction]] → [[small-sample-evaluation]]. The project sources are research documents, not lectures: [[vci-meg-report-draft]], [[vci-aazhang-talk-slides]], [[vci-aazhang-talk-outline]], and the predecessor network-science project [[net-sci-pd-eeg-fhnn]], whose FHNN setup and evaluation protocol are being reused.

## Recurring themes
- **Expressibility ≠ learnability.** McCulloch–Pitts and universal approximation say what nets *can* represent, not what GD *finds*. See [[universal-approximation]] and [[neural-nets-as-splines]].
- **Brain ↔ machine.** Hubel & Wiesel → convnets; ventral-stream untangling; face patches vs. CNN axis coding; neurons as basis functions. See [[nuisance-variation-and-disentangling]] and [[neural-nets-as-splines]].
- **Keeping gradients alive.** Init, normalization, ResNet skips, LSTM's additive cell, gradient clipping, Transformer residuals. See [[backpropagation]], [[cnn-architectures]], [[lstm-and-gru]].
- **The same autoregressive factorization everywhere.** Char-RNNs, WaveNet, GPT. See [[language-models]] and [[wavenet-and-dilated-convolution]].
- **Self-supervision at scale.** Autoencoders → MAE; word2vec → BERT/GPT; CLIP. See [[autoencoders]], [[word-embeddings]], [[vision-transformer]]. The final project's FHNN uses the same idea on graphs ([[link-prediction]]), but at very small scale.
- **RL as the objective-setter.** Atari and Go in 2015–16; RLHF/RLVR for LLMs in 2022–25. See [[reinforcement-learning-basics]] and [[llm-training-pipeline]].

## Coverage gaps
- **No PDF for Lectures 4 or 9.** Lec 4 likely covered convnets or training (Lec 3 ends with an "Intro to Convnets"). Lec 9 likely sat between gated RNNs (Lec 8) and RNN LMs (Lec 10). Both are *guesses*.
- **Graph neural networks** are not covered by any lecture PDF, yet the final project depends on them. [[graph-neural-networks]] is built from background knowledge.
- Many slides are figure-only. Formulas on concept pages marked *(background)* come from standard references, not the slide text.

## Related
[[index]] · [[timeline]] · [[people]] · [[log]]
