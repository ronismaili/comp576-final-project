# &nbsp;Brain-Network Embeddings for Predicting Cognitive Impairment After Stroke

**ELEC/COMP 576 final project: VCI minor-stroke MEG cohort**

## The idea in one paragraph

We record a person's brain activity at rest with MEG and turn it into a **brain network**: a graph whose nodes are brain regions and whose edges say how strongly two regions work in sync. The project asks one question: can we learn a compact numerical description of that graph, an **embedding**, that tells us how cognitively impaired a patient is? We try several ways of learning the embedding, some **Euclidean** (flat space) and some **hyperbolic** (curved space, such as FHNN). The main dataset is the **VCI stroke cohort**. A second cohort (MCI) supplies extra brain networks to train better embeddings. Every method goes through the same two tests:

1. How well does it understand the graph itself? (**link prediction**)  
2. How well do its embeddings predict the patient's **MoCA** cognitive category? (**classification** with random forest and SVM)

---

## 1\. The data: brain networks as adjacency matrices

### Where the networks come from

- **Recording:** 5 minutes of resting-state MEG with eyes closed.  
- **Processing:** the sensor signals are projected onto the cortex (source imaging). The brain is then divided into **90 regions** using the AAL atlas, giving one time series per region.  
- **Connectivity:** for each pair of regions we compute the **phase-locking value (PLV)** in five frequency bands. The theta band (4–8 Hz) is the main one analysed so far.

### Datasets (`PLV mats/`)

There are two datasets. **VCI is the important one**: it holds the stroke patients, their MoCA scores and the classification task. MCI is extra data used only to train better embeddings.

#### `VCI/`: the main dataset (vascular cognitive impairment after minor stroke)

- Patients with a minor ischemic stroke, recorded at up to four time points after the stroke.  
- **Two recording sites**, each with its own MEG scanner:  
  - `UTH/`: UTHealth Houston (Elekta scanner, magnetometers `MEGMAG`)  
  - `JHU/`: Johns Hopkins University (KIT scanner, `MEG`)  
- **Sessions** (one sub-folder per visit):

| Folder | Time after stroke | Files at UTH | Files at JHU | Total |
| :---- | :---- | :---- | :---- | :---- |
| `ses-01` | **1 month** | 34 | 39 | 73 |
| `ses-02` | 6 months | 16 | 25 | 41 |
| `ses-03` | 12 months | 8 | 20 | 28 |
| `ses-04` | 24 months | (no folder yet) | 9 | 9 |

- `ses-01` (1 month) is the primary session: it is the largest and matches the primary MoCA target. Patients drop out over time, so later sessions are smaller.  
- **Site effect:** the two scanners differ. Check that results do not just separate UTH from JHU, for example by stratifying the cross-validation by site or reporting results per site.

#### `MCI/`: extra data for augmentation (mild cognitive impairment cohort)

- One resting-state session per person from **two sites**: `UTH/` (60 files) and `UTSW/` (UT Southwestern, 46 files).  
- The same processing, atlas and file format as VCI.  
- **Use:** extra graphs for **Task 1 (link prediction)**. More training graphs teach the encoder what a typical brain network looks like, so it should produce better embeddings for the VCI patients. Link prediction needs no labels, so these subjects can be used freely for training.  
- **Do not** use MCI subjects in Task 2 (MoCA classification) or in any VCI test set. They are a different patient group.

### Inside each `.mat` file: where the adjacency matrix is

Each file is one recording of one subject. Loading it gives a **MATLAB struct** with these fields:

| Field | Content |
| :---- | :---- |
| `subject` | Subject code |
| `task` | `EyesClosed` (resting state) |
| `stage` | Run or session tag from the original file name |
| `channel` | Sensor type: `MEGMAG` (Elekta magnetometers) or `MEG` (KIT) |
| `whitener`, `lambda`, `atlas` | Source-imaging settings: `Scaling`, `5pc` regularization, `AAL` |
| **`band`** | **1×5 struct array, one element per frequency band** |

Each element `band(k)` contains:

| Field | Content |
| :---- | :---- |
| `name` | `Delta`, `Theta`, `Alpha`, `Beta`, `Gamma` |
| `edges` | Band limits in Hz: \[2 4\], \[4 8\], \[8 12\], \[12 30\], \[30 55\] |
| `length` | 1.8 (a processing parameter, the same in every file) |
| `label` | 90×1 cell of full region names (e.g. "Left Precentral gyrus") |
| `nick` | 90×1 cell of short region names (e.g. `lPreCG`) |
| **`plv_rms`** | **90×90 PLV adjacency matrix**, the main input |
| `ciplv_rms` | 90×90 corrected imaginary PLV (ciPLV), a variant less affected by source leakage |

**The adjacency matrix is `band(k).plv_rms`.** For theta, that is `band(2).plv_rms`.

```matlab
S = load('vciXXXX_..._AAL.mat');      % fields load into a struct
A = S.band(2).plv_rms;                % theta band, 90x90
A(1:91:end) = 0;                      % clear the diagonal (self-connections)
regions = S.band(2).nick;             % 90 region names, same order as rows/columns
```

&nbsp;

```py
import numpy as np, scipy.io as sio
S = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
A = S["band"][1].plv_rms.astype(float)   # theta (Python index 1 = MATLAB band(2))
np.fill_diagonal(A, 0)                   # clear the diagonal (self-connections)
```

**Notes on the matrices** (checked across all 257 files):

- All are 90×90, symmetric, with off-diagonal values between about 0.17 and 0.94.  
- The **diagonal is not meaningful**: it is not 1, and two entries (right amygdala and right pallidum) are `NaN`. Set the diagonal to 0 before use, or the `NaN`s will propagate.  
- Rows and columns follow the same AAL region order in every file, so matrices from different subjects, sessions and sites line up.

### What an adjacency matrix is

An **adjacency matrix** $A$ is a table that describes a graph. With 90 brain regions it has 90 rows and 90 columns:

- Row $i$ and column $j$ both refer to brain region $i$ and region $j$.  
- The entry ${A}_{ij}$ is the **strength of the connection** between those two regions. Here it is the PLV, a number between 0 (no phase coupling) and 1 (perfectly locked phases).  
- The matrix is **symmetric** (${A}_{ij}={A}_{ji}$) because the connection from region $i$ to $j$ equals the connection from $j$ to $i$.  
- The diagonal (a region with itself) carries no information and is ignored.  
- There are $90\times 89/2=4005$ unique connections per subject.

```
             region 1   region 2   region 3   ...   region 90
region 1   [   –        0.42       0.17     ...     0.08   ]
region 2   [  0.42       –         0.55     ...     0.11   ]
region 3   [  0.17      0.55        –       ...     0.31   ]
   ...
region 90  [  0.08      0.11       0.31     ...      –     ]
                      (illustrative numbers only)
```

This full matrix is a **weighted graph**. Most graph neural networks work better on a sparser graph, so we keep only each subject's **strongest 5% of connections**, which gives a **binary adjacency matrix** (${A}_{ij}=1$ if the edge is kept, 0 otherwise). The threshold is applied per subject so every graph has the same density.

> **One recording (subject × session × band) \= one graph \= one 90×90 matrix.**

---

## 2\. Embeddings: turning a graph into numbers

An **embedding** places every brain region (node) at a point in a low-dimensional space. Connected regions should land close together and unconnected regions far apart. A good embedding compresses the 4005 connections into a few numbers per region that a classifier can use.

The **geometry** of that space matters.

| Geometry | Intuition | Example methods |
| :---- | :---- | :---- |
| **Euclidean** (flat) | Ordinary space, where distances follow a ruler. Simple and well understood. | Graph autoencoder (GCN-GAE), node2vec, spectral embedding |
| **Hyperbolic** (curved) | Space expands exponentially away from the center, like branches of a tree. Hierarchical networks fit with little distortion even in a few dimensions. | **FHNN** (fully hyperbolic neural network, HyboNet), HGCN |

Brain networks contain **hubs and hierarchy**. Hyperbolic space may therefore represent them better. A useful by-product is a region's **distance from the origin (its radius)**: hub-like regions sit near the center and peripheral regions near the edge.

One of the questions this project answers is whether hyperbolic geometry is actually better than Euclidean geometry for this data, when both are compared fairly at the same size.

---

## 3\. What each participant does

Each project participant takes **one embedding method** (for example FHNN, HGCN, GCN-GAE or node2vec) and runs it through the **same two tasks**. The tasks use the same graphs, the same data splits and the same embedding dimension, so the methods can be compared directly.

### Task 1: Link prediction (does the model understand the graph?)

Link prediction is the self-supervised task that trains the graph neural network. No cognitive labels are needed.

1. Training graphs: VCI recordings, **augmented with the MCI graphs** (and optionally other bands and sessions) so the encoder sees many more brain networks than the VCI cohort alone provides.  
2. Hide a fraction of the edges in each graph (for example 10% for validation and 10% for testing).  
3. Train the model to embed the nodes using only the visible edges.  
4. Ask the model to score node pairs: does a hidden edge belong here? Score the true hidden edges and an equal number of random non-edges. FHNN uses a Fermi–Dirac decoder, which turns hyperbolic distance into an edge probability.  
5. **Report:** ROC-AUC and average precision on the held-out edges. Compare training with and without the MCI augmentation.

**Split by subject:** test on VCI subjects the model never saw during training. All sessions of one subject stay on the same side of the split. This shows whether the encoder can embed a new patient.

### Task 2: Cognitive classification (do the embeddings carry clinical information?)

1. Freeze the trained model and compute the embeddings for every **VCI** subject (`ses-01`, 1 month, for the primary target).  
2. Turn each subject's embeddings into one feature vector. Options to compare:  
   - the radius of each of the 90 regions;  
   - the mean radius within each functional subnetwork (for example default-mode or limbic);  
   - the concatenated node coordinates.  
3. Train **conventional machine-learning classifiers**, a **random forest** and a **support vector machine (SVM)**, to predict the patient's **MoCA category** (Section 4).  
4. **Report:** balanced accuracy, macro-F1 and the confusion matrix. Use stratified, subject-level cross-validation, either leave-one-subject-out or repeated k-fold.

**Baselines every participant should include:**

- **Majority-class guess:** predict the most common category for everyone. Any model must beat this.  
- **Raw connectivity:** feed the PLV edges directly to the same classifiers, without an embedding.  
- **Node degree:** the number of connections per region. This tests whether the embedding learns more than simple hub counts.  
- **Shuffled-label (permutation) test:** retrain on randomly shuffled labels to check that the result is not due to chance.

---

## 4\. The target: MoCA

The **Montreal Cognitive Assessment (MoCA)** is a short pen-and-paper test of cognitive function, used widely to screen for mild cognitive impairment and dementia, including after stroke. It takes about 10 minutes and is scored out of **30 points**. It covers:

| Domain | Example item |
| :---- | :---- |
| Visuospatial / executive | Trail-making, copying a cube, drawing a clock |
| Naming | Naming three animals from pictures |
| Memory | Recalling five words after a delay |
| Attention | Repeating digit sequences, serial subtraction by 7 |
| Language | Sentence repetition, verbal fluency |
| Abstraction | Explaining how two items are alike |
| Orientation | Date, month, year, day, place, city |

One point is added for people with 12 years of education or fewer. **Higher scores mean better cognition.**

### Our three classes

| Class | MoCA score | Meaning |
| :---- | :---- | :---- |
| **Normal** | ≥ 26 | No measurable impairment (the standard MoCA cutoff) |
| **Mild impairment** | 19–25 (\< 26\) | Mild cognitive impairment |
| **Severe impairment** | ≤ 18 (\< 19\) | More pronounced impairment |

*Notes:*

- The primary target is the MoCA taken at **1 month**, the same visit as the `ses-01` MEG scan. Follow-up scores at 6, 12 and 24 months (`ses-02` to `ses-04`) are secondary or exploratory.  
- In the clinical literature the lowest band here is often called "moderate" impairment. We use "severe" as a project label for the lowest group.  
- The severe class is expected to be **small**. Check the class counts before training. Use class weights or balanced accuracy, and if the class is too small to evaluate, fall back to normal vs impaired (\< 26).

---

## 5\. The pipeline at a glance

```
VCI (UTH + JHU, ses-01..04)        MCI (UTH + UTSW)
  main dataset, MoCA labels          augmentation only, no labels
        │                                  │
        └──────────── .mat files ──────────┘
                         │  band(2).plv_rms  (theta)
                         ▼
90×90 adjacency matrix  ──►  zero diagonal, keep top 5% edges per subject
        │
        ▼
Embedding method (one per participant)
   Euclidean: GCN-GAE · node2vec · spectral
   Hyperbolic: FHNN · HGCN
        │
        ├──► TASK 1: Link prediction (train on VCI + MCI) ──► ROC-AUC, average precision
        │
        ▼
VCI node embeddings ──► features (radius per region / per subnetwork / coordinates)
        │
        ▼
TASK 2: Random forest · SVM ──► MoCA class (normal / mild / severe)
                                ──► balanced accuracy, macro-F1, vs baselines
```

---

## 6\. Expected outcome

The project produces a table comparing every embedding method on both tasks, side by side with the baselines. The table should answer three questions:

1. **Which geometry represents brain networks best?** (Task 1\)  
2. **Which embeddings carry the most information about cognitive impairment?** (Task 2\)  
3. **Do learned embeddings beat simple features** such as raw connectivity and node degree?

---

## 7\. Related work with public code

### What our data size calls for

|  | Count |
| :---- | :---- |
| Graphs in total | **257** (VCI 151 \+ MCI 106), 90 AAL regions each |
| × 5 frequency bands | 1,285 graphs available for link-prediction pretraining |
| VCI at 1 month (`ses-01`) | 73 recordings; about 53 or more with MoCA labels |
| Edges per graph after the top-5% threshold | about 200 of 4,005 |
| Node features | none; use one-hot region IDs or each region's 90-value connectivity row |

We therefore favour methods that:

- have **public code**;  
- were tested on **tens to a few hundred graphs** (not thousands);  
- predict at the **graph level** from about 50–70 labels;  
- assume a **fixed node order** (the same 90 regions in every graph).

**Our own code already covers the core comparison.** `fhnn_vci_public/config.py` offers seven encoders in one link-prediction pipeline: Euclidean `Shallow`, `MLP`, `GCN` and `GAT`, and hyperbolic `HNN`, `HGCN` and `HyboNet`. A size-matched Euclidean-vs-hyperbolic comparison is mostly a change of the `model` and `manifold` settings.

### ★ Most promising: public code and a data size close to ours

1. **BrainGB.** Cui, H., Dai, W., Zhu, Y., Kan, X., Chen Gu, A. A., Lukemire, J., Zhan, L., He, L., Guo, Y., & Yang, C. (2023). BrainGB: A benchmark for brain network analysis with graph neural networks. *IEEE Transactions on Medical Imaging, 42*(2), 493–506.

   - Paper: [https\://doi.org/10.1109/TMI.2022.3218745](https://doi.org/10.1109/TMI.2022.3218745) (preprint [https\://arxiv.org/abs/2204.07054](https://arxiv.org/abs/2204.07054))  
   - Code: [https\://github.com/HennyJie/BrainGB](https://github.com/HennyJie/BrainGB)  
   - *Why:* the same group's small cohorts are nearly our size: HIV, 70 subjects with **90 AAL regions**; bipolar disorder, 97 subjects. Node features, message passing and pooling are separate modules, so it makes a ready deep-learning baseline for Task 2\.  
2. **IBGNN.** Cui, H., Dai, W., Zhu, Y., Li, X., He, L., & Yang, C. (2022). Interpretable graph neural networks for connectome-based brain disorder analysis. *Medical Image Computing and Computer Assisted Intervention (MICCAI 2022\)*.

   - Paper: [https\://arxiv.org/abs/2207.00813](https://arxiv.org/abs/2207.00813)  
   - Code: [https\://github.com/HennyJie/IBGNN](https://github.com/HennyJie/IBGNN)  
   - *Why:* tested on the same HIV and bipolar cohorts. It handles signed or weighted edges and highlights the regions and connections that drive a prediction. These can be compared with the regions flagged in the VCI report.  
3. **PTGB.** Yang, Y., Cui, H., & Yang, C. (2023). PTGB: Pre-train graph neural networks for brain network analysis. *Proceedings of the Conference on Health, Inference, and Learning (CHIL 2023\)*, PMLR 209\.

   - Paper: [https\://proceedings.mlr.press/v209/yang23a.html](https://proceedings.mlr.press/v209/yang23a.html) (preprint [https\://arxiv.org/abs/2305.14376](https://arxiv.org/abs/2305.14376))  
   - Code: [https\://github.com/Owen-Yang-18/BrainNN-PreTrain](https://github.com/Owen-Yang-18/BrainNN-PreTrain)  
   - *Why:* designed for **scarce labels**. It pretrains without labels on other cohorts and then fine-tunes, which is our MCI → VCI augmentation plan.  
4. **HGCN.** Chami, I., Ying, R., Ré, C., & Leskovec, J. (2019). Hyperbolic graph convolutional neural networks. *Advances in Neural Information Processing Systems 32 (NeurIPS 2019\)*.

   - Paper: [https\://arxiv.org/abs/1910.12933](https://arxiv.org/abs/1910.12933)  
   - Code: [https\://github.com/HazyResearch/hgcn](https://github.com/HazyResearch/hgcn)  
   - *Why:* the parent code base of `fhnn_vci_public`. It runs Euclidean and hyperbolic encoders through the same link-prediction pipeline; use its configurations as reference settings.  
5. **HyboNet (FHNN).** Chen, W., Han, X., Lin, Y., Zhao, H., Liu, Z., Li, P., Sun, M., & Zhou, J. (2022). Fully hyperbolic neural networks. *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (ACL 2022\)*.

   - Paper: [https\://arxiv.org/abs/2105.14686](https://arxiv.org/abs/2105.14686)  
   - Code: [https\://github.com/chenweize1998/fully-hyperbolic-nn](https://github.com/chenweize1998/fully-hyperbolic-nn) (`gcn/` folder)  
   - *Why:* the original FHNN model. The repository dates from about 2022 and has no environment file, so run it with our `environment.yml`.  
6. **Graph autoencoder (GAE / VGAE).** Kipf, T. N., & Welling, M. (2016). Variational graph auto-encoders. *NeurIPS Workshop on Bayesian Deep Learning*.

   - Paper: [https\://arxiv.org/abs/1611.07308](https://arxiv.org/abs/1611.07308)  
   - Code: `torch_geometric.nn.GAE` / `VGAE` in PyTorch Geometric (see 8\)  
   - *Why:* the standard Euclidean link-prediction embedding, a few dozen lines on top of PyTorch Geometric.  
7. **node2vec.** Grover, A., & Leskovec, J. (2016). node2vec: Scalable feature learning for networks. *Proceedings of the 22nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD 2016\)*, 855–864.

   - Paper: [https\://arxiv.org/abs/1607.00653](https://arxiv.org/abs/1607.00653)  
   - Code: `torch_geometric.nn.Node2Vec`; original at [https\://github.com/aditya-grover/node2vec](https://github.com/aditya-grover/node2vec)  
   - *Why:* a shallow, random-walk Euclidean embedding. Fast on 90-node graphs.  
8. **PyTorch Geometric** (library behind 6 and 7). Fey, M., & Lenssen, J. E. (2019). Fast graph representation learning with PyTorch Geometric. *ICLR Workshop on Representation Learning on Graphs and Manifolds*.

   - Paper: [https\://arxiv.org/abs/1903.02428](https://arxiv.org/abs/1903.02428)  
   - Code: [https\://github.com/pyg-team/pytorch\_geometric](https://github.com/pyg-team/pytorch_geometric)

**Closest prior work: hyperbolic embeddings of MEG brain networks.** PDFs are in this folder.

9. Baker, C., Suárez-Méndez, I., Smith, G., Marsh, E. B., Funke, M., Mosher, J. C., Maestú, F., Xu, M., & Pantazis, D. (2024). Hyperbolic graph embedding of MEG brain networks to study brain alterations in individuals with subjective cognitive decline. *IEEE Journal of Biomedical and Health Informatics, 28*(12), 7357\.

   - Paper: [https\://doi.org/10.1109/JBHI.2024.3416890](https://doi.org/10.1109/JBHI.2024.3416890)  
   - Introduces the **node-radius** feature.  
10. Ramirez, H., Tabarelli, D., Brancaccio, A., Belardinelli, P., Marsh, E. B., Funke, M., Mosher, J. C., Maestú, F., Xu, M., & Pantazis, D. (2025). Fully hyperbolic neural networks: A novel approach to studying aging trajectories. *IEEE Journal of Biomedical and Health Informatics, 29*(6), 4463\.

    - Paper: [https\://doi.org/10.1109/JBHI.2025.3540937](https://doi.org/10.1109/JBHI.2025.3540937)  
    - The FHNN design on MEG that `fhnn_vci_public` follows.

### ◐ Usable, with care: public code, but a poorer fit for our data size

11. **GraphMAE.** Hou, Z., Liu, X., Cen, Y., Dong, Y., Yang, H., Wang, C., & Tang, J. (2022). GraphMAE: Self-supervised masked graph autoencoders. *Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD 2022\)*.

    - Paper: [https\://arxiv.org/abs/2205.10803](https://arxiv.org/abs/2205.10803)  
    - Code: [https\://github.com/THUDM/GraphMAE](https://github.com/THUDM/GraphMAE)  
    - *Fit:* includes graph-classification scripts for small benchmark sets. A self-supervised alternative to link prediction; needs adapting to our data format.  
12. **PyG-SSL.** Zheng, L., Jing, B., Li, Z., Zeng, Z., Wei, T., Ai, M., He, X., Liu, L., Fu, D., You, J., Tong, H., & He, J. (2024). PyG-SSL: A graph self-supervised learning toolkit. *arXiv:2412.21151*.

    - Paper: [https\://arxiv.org/abs/2412.21151](https://arxiv.org/abs/2412.21151)  
    - Code: [https\://github.com/iDEA-iSAIL-Lab-UIUC/pyg-ssl](https://github.com/iDEA-iSAIL-Lab-UIUC/pyg-ssl)  
    - *Fit:* GraphMAE, GraphCL, BGRL and DGI in one package. The easiest way to compare contrastive and masked pretraining; check installation first.  
13. **BrainNetCNN.** Kawahara, J., Brown, C. J., Miller, S. P., Booth, B. G., Chau, V., Grunau, R. E., Zwicker, J. G., & Hamarneh, G. (2017). BrainNetCNN: Convolutional neural networks for brain networks; towards predicting neurodevelopment. *NeuroImage, 146*, 1038–1049.

    - Paper: [https\://doi.org/10.1016/j.neuroimage.2016.09.046](https://doi.org/10.1016/j.neuroimage.2016.09.046)  
    - Code: [https\://github.com/jeremykawahara/ann4brains](https://github.com/jeremykawahara/ann4brains) (original, Caffe) and [https\://github.com/nicofarr/brainnetcnnVis\_pytorch](https://github.com/nicofarr/brainnetcnnVis_pytorch) (PyTorch)  
    - *Fit:* works on the full 90×90 matrix with no threshold and was built for a small clinical cohort. A non-graph deep baseline.  
14. **Brain Network Transformer.** Kan, X., Dai, W., Cui, H., Zhang, Z., Guo, Y., & Yang, C. (2022). Brain network transformer. *Advances in Neural Information Processing Systems 35 (NeurIPS 2022\)*.

    - Paper: [https\://arxiv.org/abs/2210.06681](https://arxiv.org/abs/2210.06681)  
    - Code: [https\://github.com/Wayfear/BrainNetworkTransformer](https://github.com/Wayfear/BrainNetworkTransformer)  
    - *Fit:* popular and strong, but tuned on cohorts of about 1,000 or more subjects (ABIDE, ABCD). Likely to overfit about 53 labels; use heavy regularization or freeze it as a feature extractor.  
15. **BrainGFM.** Wei, X., Zhao, K., Jiao, Y., He, L., & Zhang, Y. (2026). A brain graph foundation model: Pre-training and prompt-tuning across broad atlases and disorders. *International Conference on Learning Representations (ICLR 2026\)*.

    - Paper: [https\://arxiv.org/abs/2506.02044](https://arxiv.org/abs/2506.02044)  
    - Code: [https\://github.com/weixinxu666/BrainGFM](https://github.com/weixinxu666/BrainGFM)  
    - *Fit:* pretrained on 27 fMRI datasets. Released weights, AAL-90 support and fMRI → MEG transfer are unconfirmed. A stretch goal.  
16. **Hypformer.** Yang, M., Verma, H., Zhang, D. C., Liu, J., King, I., & Ying, R. (2024). Hypformer: Exploring efficient transformer fully in hyperbolic space. *Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD 2024\)*.

    - Paper: [https\://doi.org/10.1145/3637528.3672039](https://doi.org/10.1145/3637528.3672039) (preprint [https\://arxiv.org/abs/2407.01290](https://arxiv.org/abs/2407.01290))  
    - Code: [https\://github.com/Graph-and-Geometric-Learning/hyperbolic-transformer](https://github.com/Graph-and-Geometric-Learning/hyperbolic-transformer)  
    - *Fit:* built for very large graphs, so overkill for 90 nodes. Could serve as an attention readout over nodes.  
17. **HypLL.** van Spengler, M., Wirth, P., & Mettes, P. (2023). HypLL: The hyperbolic learning library. *Proceedings of the 31st ACM International Conference on Multimedia (ACM MM 2023), Open Source Software Competition*.

    - Paper: [https\://arxiv.org/abs/2306.06154](https://arxiv.org/abs/2306.06154)  
    - Code: [https\://github.com/maxvanspengler/hyperbolic\_learning\_library](https://github.com/maxvanspengler/hyperbolic_learning_library)  
    - *Fit:* PyTorch-style hyperbolic layers, with no graph layers yet. Useful only for building custom hyperbolic heads.

### Background reading: no public code found, but it shapes the design

18. Katsman, I., & Gilbert, A. (2025). Shedding light on problems with hyperbolic graph learning. *Transactions on Machine Learning Research (TMLR)*.

    - Paper: [https\://arxiv.org/abs/2411.06688](https://arxiv.org/abs/2411.06688)  
    - Euclidean models with **matched parameter counts** match or beat hyperbolic ones, so compare at equal size.  
19. Han, K., Su, Y., He, L., Zhan, L., Plis, S., Calhoun, V., & Yang, C. (2025). Rethinking functional brain connectome analysis: Do graph deep learning models help? *arXiv:2501.17207*.

    - Paper: [https\://arxiv.org/abs/2501.17207](https://arxiv.org/abs/2501.17207)  
    - Classical machine learning is competitive on connectomes, which is why the raw-connectivity and degree baselines are required.  
20. Wang, Q., Wang, W., Fang, Y., Li, H.-J., Bozoki, A., & Liu, M. (2024). Topology-aware graph augmentation for predicting clinical trajectories in neurocognitive disorders. *arXiv:2411.00888*.

    - Paper: [https\://arxiv.org/abs/2411.00888](https://arxiv.org/abs/2411.00888)  
    - Hub-preserving node dropping and weight-dependent edge removal. Simple to implement for augmenting the VCI and MCI graphs.

### Suggested split: one method per participant

All participants share the same graphs, splits, embedding dimension, and RF/SVM stage.

| Participant | Method | Geometry | Code |
| :---- | :---- | :---- | :---- |
| 1 | FHNN / HyboNet | Hyperbolic | `fhnn_vci_public`, `model=HyboNet` |
| 2 | HGCN | Hyperbolic | `fhnn_vci_public`, `model=HGCN` |
| 3 | GCN autoencoder (same size as 1–2) | Euclidean | `fhnn_vci_public`, `model=GCN`, `manifold=Euclidean` |
| 4 | node2vec or VGAE | Euclidean (shallow) | PyTorch Geometric |
| Optional | GraphMAE or PTGB pretraining on MCI | Euclidean | THUDM/GraphMAE · BrainNN-PreTrain |
| Baselines | BrainGB GCN; raw edges and node degree → RF/SVM | — | BrainGB · scikit-learn |

*Most citations and links were checked against publisher, arXiv or PDF listings in November 2026\. The details of the older classics (6, 7, 8 and 13: page numbers, DOIs, the original-code links) come from memory, so confirm them before final submission. None of the repositories has been run on our data yet. Check each one's environment before relying on it.*

---

## Folder contents

| Path | What it is |
| :---- | :---- |
| `fhnn_vci_public/` | FHNN (HyboNet) code: data import, training, visualization (see its own README) |
| `PLV mats/VCI/` | **Main dataset:** VCI PLV matrices by site (`UTH`, `JHU`) and session (`ses-01` \= 1 m, `ses-02` \= 6 m, `ses-03` \= 12 m, `ses-04` \= 24 m) |
| `PLV mats/MCI/` | Augmentation dataset: MCI PLV matrices by site (`UTH`, `UTSW`) |
| `Ramirez et al. 2025`, `Baker et al. 2024` (PDFs) | Reference papers on hyperbolic embeddings of MEG brain networks |
| `net_sci_project_final.pdf` | Earlier course project that applied FHNN to Parkinson's EEG; its code and evaluation protocol are reused here |

The PLV matrices are research data. Do not share them publicly, and keep them out of version control.