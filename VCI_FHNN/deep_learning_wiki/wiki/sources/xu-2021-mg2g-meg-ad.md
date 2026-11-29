---
title: "Xu et al. 2021: A Graph Gaussian Embedding Method (MG2G) for Predicting Alzheimer's Disease Progression with MEG Brain Networks"
type: source
raw: "raw/Xu et al. - 2021 - A Graph Gaussian Embedding Method for Predicting A.pdf · raw/md/xu-2021-graph-gaussian-embedding-ad.md"
authors: Xu, Lopez Sanz, Garces, Maestú, Li, Pantazis
date: 2021 (IEEE Trans. Biomed. Eng. 68(5):1579–1588; doi 10.1109/TBME.2021.3049199)
sources: [xu-2021-mg2g-meg-ad]
tags: [final-project, prior-work, meg, graph-embedding, gaussian-embedding, mci, alzheimer, link-prediction, node2vec]
updated: 2026-11-27
---

# Xu et al. 2021: Graph Gaussian Embedding of MEG Networks for MCI → AD Prediction

The predecessor of the hyperbolic MEG papers, from the same group (Xu, Pantazis, Maestú). The **multiple graph Gaussian embedding model (MG2G)** maps each brain region of each subject to a **Gaussian distribution** (a mean and a diagonal variance) in a low-dimensional latent space. It is trained without labels. The authors use link prediction to choose the embedding size. Then they feed the embeddings to 10 shallow classifiers to separate controls, stable MCI and progressive MCI. A Wasserstein-distance test finds the regions that differ between groups. It is the first source in this wiki that uses **MCI conversion**, a longitudinal outcome like the 6-month MoCA task of the [[final-project]]. The MarkItDown text strips spaces. Tables and figures were read from rendered pages (2026-11-27). Values read from a bar chart are marked *(figure)*.

## Data
- Madrid cohort (Hospital Universitario San Carlos): **53 neurotypical controls (NC) and 76 MCI** ("MCI due to AD", NIA-AA criteria, reduced hippocampal volume). Age 65–80.
- Follow-up about **3 years**: **48 stable MCI (sMCI)** and **28 progressive MCI (pMCI)**, who met the criteria for probable AD.
- 3–5 min eyes-closed resting MEG, Elekta Vectorview, Maxfilter tSSS, 2 s epochs, FieldTrip artifact rejection. The number of clean epochs and head movement did not differ between groups.
- Overlapping-spheres forward model, **dSPM** cortical maps (Brainstorm), **68 Desikan–Killiany regions** (cortical only).
- Alpha band 8–12 Hz (Kaiser FIR). Connectivity: **normalized mutual information** $I(X,Y)/\sqrt{H(X)H(Y)}$, which captures linear and non-linear dependence. Weighted 68×68 graphs, **no threshold**.

## Model (MG2G)
- A generalization of Graph2Gauss (Bojchevski & Günnemann 2018) from one binary graph to **many weighted graphs**. All subjects' graphs go in together.
- Encoder: one hidden layer of 64 ReLU units. Outputs per node: mean $\mu_i \in \mathbb{R}^{L/2}$ and variance $\sigma_i = \mathrm{elu}(\cdot)+1 \in \mathbb{R}^{L/2}$, so $L$ is the total embedding size.
- Loss: square-exponential ranking loss on the **KL-divergence energy** of node triplets. Triplets come from shortest-path "hops" in the weighted graph, so the loss uses higher-order proximity, not only direct edges.
- Adam, lr 1e-3, up to 1300 epochs, TensorFlow 1.14.

## Choosing the embedding size by link prediction
- Edges split **85% train / 10% validation / 5% test**, with equal numbers of non-edges added to validation and test. Link score = KL divergence between the two node Gaussians.
- $L \in \{2, 4, 8, 16, 32\}$. Test AUC is about 0.79, 0.88, 0.87, **0.96**, 0.92 *(figure, Fig. 2B)*. $L=16$ is best on validation and test. $L=2$ is worst. The authors say $L=32$ "probably exceeded the latent dimension" and fits noise.
- The edges are split, not the subjects, so the test is filling in edges of graphs the model has seen. Compare the subject-level split in [[net-sci-pd-eeg-fhnn]] and [[link-prediction]].

## Classification (Fig. 3)
- MG2G with $L=16$. Features go to **10 scikit-learn classifiers** (nearest neighbours, linear and RBF SVM, Gaussian process, decision tree, RF, MLP, AdaBoost, naive Bayes, QDA). Each uses 5-fold CV. The reported number is the **accuracy averaged over the 10 classifiers**.
- Mean accuracy: **NC/sMCI/pMCI 61%, NC/sMCI 79%, sMCI/pMCI 78%, NC/pMCI 82%**.
- Baseline: **node2vec** with $L \in \{8, 16\}$ and $p=1$, $q \in \{2, 4, 30\}$. node2vec was lower on every task. Its best setting was $L=8$, $q=4$. In the box plots, the best node2vec box is close to MG2G on sMCI/pMCI and NC/pMCI, and the boxes overlap *(figure)*.
- The supplement has AUC plots, which this wiki has not seen.

### What the paper does not say
- How the 68 node Gaussians become one feature vector per subject.
- Whether MG2G was trained on the test-fold subjects. MG2G takes "all subjects together", and the embedding was trained before the CV. So the test subjects' graphs probably shaped the embedding (**transductive**). No labels enter MG2G, so this is not a label leak, but it is optimistic for new subjects *(own reading)*.
- Class balance: 48 vs 28 in sMCI/pMCI, so always "sMCI" gives 63% accuracy. The 3-class majority rate is 48/129 = 37%. Accuracy without balanced accuracy, CIs or a permutation test is hard to judge ([[small-sample-evaluation]]).
- No hyperparameter tuning is reported for the classifiers, and no feature selection.

## Regions with group effects (Tables II–III, Fig. 4)
- For each region, the **2-Wasserstein distance** between two subjects' Gaussians: $W_2^2 = \|\mu_i-\mu_j\|_2^2 + \|\Sigma_i^{1/2}-\Sigma_j^{1/2}\|_F^2$.
- **Group Cluster Index (GCI)** = mean between-group $W_2^2$ − half of each within-group mean. Positive GCI = the groups cluster apart in that region.
- One-sided permutation test (1000 label shuffles), FDR over the 68 regions.
- NC/sMCI: **34 regions** (20 left, 14 right), mainly frontal and temporal (parahippocampal, entorhinal, temporal pole, orbitofrontal). sMCI/pMCI: **18 regions** (frontal, temporal, parietal). NC/pMCI: **19 regions**.
- Common to all three comparisons: lateral orbitofrontal L, pars orbitalis R, rostral anterior cingulate R.
- All 34 GCI values lie between 1.785 and 1.805, and all p values between .017 and .048. The effect size is not interpretable from the table alone.

## Internal problems found on reading
- **Table I statistics do not match the means and SDs** *(own check)*. Age 69.6 ± 4.6 (NC, n = 53) vs 73.7 ± 5.1 (MCI, n = 76) is reported as $t=0.783$, $p=.435$. A Welch t-test on these values gives $t \approx 4.8$. MMSE 29.4 ± 0.75 vs 26.6 ± 2.75 is reported as $t=0.127$, $p=.899$, but gives $t \approx 8.4$. So the groups probably **differ in age**, and age was not a covariate.
- The paper calls the groups "age-matched".
- The authors note that mutual information may be sensitive to **source leakage**, and suggest a leakage-robust measure for replication.

## What the final project takes from it
- A **non-hyperbolic, label-free embedding baseline** with an uncertainty term. The variance vector is a feature that a point embedding does not have.
- A **longitudinal outcome** (3-year MCI conversion) predicted from one baseline MEG, the same design as the VCI 6-month MoCA task ([[final-project-study-design]]).
- **node2vec as a baseline** is in the project plan ([[project-readme]]). Here it lost to MG2G, but the comparison used mean accuracy over 10 untuned classifiers.
- A node-level group test (GCI with permutations and FDR) that also works for hyperbolic distances.
- Warnings: use subject-level splits, fit the embedding on training subjects only, report balanced accuracy with CIs, and check the demographic table.

## Related
[[link-prediction]] · [[graph-neural-networks]] · [[word-embeddings]] · [[variational-autoencoder]] · [[meg-functional-connectivity]] · [[small-sample-evaluation]] · [[baker-2024-hyperbolic-meg-scd]] · [[ramirez-2025-fhnn-aging]] · [[final-project]]

## Sources
[[xu-2021-mg2g-meg-ad]]
