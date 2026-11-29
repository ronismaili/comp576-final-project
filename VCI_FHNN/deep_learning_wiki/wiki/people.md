---
title: People
type: overview
updated: 2026-11-11
---

# People

Researchers cited in the lectures, grouped by area, with what the course credits them for.

## Course lecturers
- **Ankit B. Patel**: Baylor College of Medicine (Neuroscience) + Rice ECE/CS. PhD Harvard 2008; worked at MIT Lincoln Lab and in high-frequency trading; postdoc with Rich Baraniuk. Research: DL theory × computational neuroscience (ankitlab.co). → [[nn-as-splines]], [[neural-nets-as-splines]]
- **Salman S. Khan**: Rice ECE. → [[lec05-intro-to-convnets]], [[lec06-species-of-convnets]], [[lec07-intro-to-transformers]]
- **Patel Lab collaborators:** Justin Sahs, Ryan Pyle, Aneel Damaraju, Josue Caro, Andy Lu, Yilong Ju, Weili Nie; Fabio Anselmi. → [[implicit-regularization]]

## Neuroscience roots
- **McCulloch & Pitts**: threshold-logic neurons (1943). **Walter Pitts**' life story. → [[early-neuron-models]]
- **Donald Hebb**: Hebbian learning. → [[early-neuron-models]], [[hopfield-networks]]
- **Hubel & Wiesel**: simple/complex cells in V1 (Nobel Prize). → [[convolutional-layer]]
- **J. J. DiCarlo**: ventral-stream object-manifold untangling. → [[nuisance-variation-and-disentangling]]
- **Riesenhuber & Poggio**: HMAX. **Tsao (Chang & Tsao)**: face-patch axis coding. → [[lec01-intro-deep-learning]]

## Foundations and learning
- **Frank Rosenblatt**: perceptron. **Minsky & Papert**: XOR critique. → [[early-neuron-models]]
- **Kelley, Bryson, Dreyfus, Linnainmaa, Werbos; Rumelhart, Hinton & Williams**: backprop lineage. → [[backpropagation]]
- **George Cybenko, Kurt Hornik**: universal approximation. → [[universal-approximation]]
- **John Hopfield**: associative-memory networks. → [[hopfield-networks]]
- **Glorot & Bengio; Kaiming He**: initialization. **Saxe; Sussillo & Abbott; Mishkin & Matas; Krähenbühl**. → [[weight-initialization]]
- **Ba, Kiros, Hinton**: layer norm. **Liao, Kawaguchi, Poggio**: streamlined normalization. → [[normalization]]
- **Hanin & Rolnick; Jacot (NTK); Belkin (double descent); Neyshabur & Srebro; Baraniuk; Du & Arora**: theory. → [[implicit-regularization]]

## Vision
- **Kunihiko Fukushima**: Neocognitron. **Yann LeCun**: convnets, LeNet, stereo convnets (with Jure Žbontar). → [[convolutional-layer]]
- **Krizhevsky (AlexNet); Simonyan & Zisserman (VGG); Szegedy (GoogLeNet); He et al. (ResNet, MAE)**. → [[cnn-architectures]]
- **Fei-Fei Li, Andrej Karpathy, Justin Johnson**: CS231n material used throughout Lec 3 and 5.
- **Zeiler & Fergus; Simonyan; Gatys, Ecker & Bethge; Chris Olah**: visualization. → [[visualizing-convnets]]
- **Long & Shelhamer (FCN); Ronneberger (U-Net); Ranftl (DPT)**. → [[segmentation-and-dense-prediction]]
- **Taigman (DeepFace); Schroff (FaceNet)**. → [[siamese-networks-and-face-recognition]]
- **Dosovitskiy (ViT); Radford (CLIP)**. → [[vision-transformer]]

## Generative models
- **Andrew Ng**: sparse autoencoders (UFLDL). → [[autoencoders]]
- **Kingma & Welling** *(background)*: VAE. → [[variational-autoencoder]]
- **Goodfellow** *(background)*: GANs. **Isola (Pix2Pix)**. → [[generative-adversarial-networks]]
- **van den Oord**: WaveNet. → [[wavenet-and-dilated-convolution]]
- **Ho & Salimans**: classifier-free guidance. **Lilian Weng**: diffusion explainer. → [[diffusion-and-flow-models]]

## Sequences and language
- **Hochreiter & Schmidhuber**: LSTM. **Cho; Chung, Gulcehre, Cho, Bengio**: GRU. **Alex Graves, Navdeep Jaitly**: speech LSTMs. → [[lstm-and-gru]]
- **Pascanu**: gradient clipping. **Xu, Huang, Li**: variance growth. **Herbert Jaeger**: echo state networks. **Richard Socher, Denny Britz**: tutorials. → [[recurrent-neural-networks]]
- **Andrej Karpathy**: char-RNN, "Unreasonable Effectiveness". **Kim, Jernite, Sontag, Rush**: char-aware LMs. → [[language-models]]
- **Mikolov**: word2vec. **Pennington/Socher**: GloVe. **Goldberg & Levy**: word2vec = PMI factorization. **Bojanowski, Joulin**: subwords. → [[word-embeddings]]
- **Vaswani et al.**: Transformer. **Devlin**: BERT. **Raffel**: T5. **Brown**: GPT-3. → [[attention-and-transformers]]

## Reinforcement learning
- **David Silver**: ICML 2016 deep RL tutorial (basis of Lec 11), AlphaGo. → [[reinforcement-learning-basics]], [[deep-rl-applications]]
- **Mnih (DQN, A3C); van Hasselt (Double DQN); Schaul (prioritized replay); Wang (dueling); Bellemare**. → [[deep-q-networks]], [[policy-gradients-and-actor-critic]]
- **Zoph & Le**: NAS. **Jaderberg**: UNREAL. **Junhyuk Oh**: learned Atari models. → [[deep-rl-applications]]

## LLM era ([[llm-lecture]])
- **Rafailov, Ivison**: DPO. **Zheng**: LLM-as-judge. **Nathan Lambert**: Tülu 3 / Interconnects. → [[llm-training-pipeline]]
- **Tri Dao**: FlashAttention. **Lewis**: RAG. **Wei, Kojima, Yao, Besta**: CoT / ToT / GoT. **Schick**: Toolformer. → [[llm-inference-and-applications]]
- **Shazeer**: Mixture of Experts. **Jolicoeur-Martineau**: Tiny Recursive Model. → [[large-language-models]]
- **Melanie Mitchell**: abstraction tests. **Yudkowsky, Marcus, Hinton, Bengio, LeCun, Ng, Sutskever**: the x-risk debate. → [[llm-limitations-and-safety]]

## Final project ([[final-project]])
- **Yash S. Vakilna** (UTHealth Houston, McGovern Medical School): author of the VCI MEG report and talk. **Nastaran Lotfi, John C. Mosher**: co-authors. → [[vci-meg-report-draft]], [[vci-aazhang-talk-slides]]
- **Behnaam Aazhang** (Rice ECE; neuroengineering *(affiliation background)*): host group for the talk. → [[vci-aazhang-talk-outline]]
- **Elisabeth B. Marsh**: minor stroke as a network disorder (PNAS 2020); co-author on the FHNN papers. **Michael Funke**: co-author on the FHNN papers. → [[final-project]]
- **Hugo Ramirez et al.**: FHNN for MEG aging trajectories (JBHI 2025). **Cole Baker et al.**: hyperbolic MEG embedding in subjective cognitive decline (JBHI 2024). → [[ramirez-2025-fhnn-aging]], [[baker-2024-hyperbolic-meg-scd]], [[hyperbolic-neural-networks]]
- **Ricardo Bruña**: `meeg_analysis` preprocessing pipeline (UCM Madrid); ciPLV *(background)*. **M. E. López**: PLV in progressive MCI. **J. M. Buldú**: network reorganization in MCI. → [[meg-functional-connectivity]], [[brain-network-graph-metrics]]
- **Tzourio-Mazoyer et al.**: AAL atlas. → [[meg-functional-connectivity]]
- **Arun Singh, Nandakumar Narayanan, James Cavanagh et al.**: PD resting hdEEG dataset (U. Iowa; OpenNeuro ds004584). **Ole Jensen et al.**: the M/EEG "connectivity crisis". **Yeo, Schaefer**: cortical network parcellations. **Tadel, Baillet, Mosher, Pantazis, Leahy**: Brainstorm. **Pascual-Marqui**: sLORETA. → [[net-sci-pd-eeg-fhnn]], [[meg-functional-connectivity]]
- **Mengjia Xu, Dimitrios Pantazis, Fernando Maestú**: co-authors on the FHNN/hyperbolic MEG papers (Ramirez 2025, Baker 2024). Pantazis's GitHub hosts `fhnn_vci_public`. Xu is first author of MG2G, the Gaussian-embedding predecessor (TBME 2021, with **David López-Sanz, Pilar Garcés, Quanzheng Li**). → [[hyperbolic-neural-networks]], [[fhnn-vci-code]], [[xu-2021-mg2g-meg-ad]]
- **Yongqiang Yu, Zhongwu Sun et al.** (Anhui Medical University): fMRI small-world networks in subcortical VCI (PLoS ONE 2015). → [[yu-2015-svci-fmri-small-world]]
- **Bojchevski & Günnemann**: Graph2Gauss (ICLR 2018), the base of MG2G. **Grover & Leskovec**: node2vec. **Law et al.**: Lorentz centroid of the squared distance (ICML 2019), used by the FHNN aggregation. **Lou et al.**: differentiable Fréchet mean (ICML 2020), used by Baker's HGCN. → [[xu-2021-mg2g-meg-ad]], [[ramirez-2025-fhnn-aging]], [[baker-2024-hyperbolic-meg-scd]]
- **Chami, Ying, Ré, Leskovec**: HGCN (NeurIPS 2019). **Chen, Han, Lin et al.**: HyboNet / fully hyperbolic NNs (ACL 2022). **Cui, Yang et al.**: BrainGB, IBGNN, PTGB. **Katsman & Gilbert**: problems with hyperbolic graph learning (TMLR 2025). → [[project-readme]]
- *(background)* **Nickel & Kiela**: Poincaré embeddings. **Ganea et al.**: HNN. **Chami et al.**: HGCN. **Chen et al.**: fully hyperbolic NNs. **Kipf & Welling**: GCN, GAE. **Kawahara et al.**: BrainNetCNN. → [[hyperbolic-neural-networks]], [[graph-neural-networks]]
