---
title: Hyperbolic Neural Networks (HGCN, FHNN)
type: concept
sources: [vci-meg-report-draft, vci-aazhang-talk-outline, net-sci-pd-eeg-fhnn, baker-2024-hyperbolic-meg-scd, ramirez-2025-fhnn-aging, xu-2021-mg2g-meg-ad]
tags: [final-project, gnn, hyperbolic, embeddings, architecture]
updated: 2026-11-16
---

# Hyperbolic Neural Networks

[[graph-neural-networks]] whose node representations live on a [[hyperbolic-geometry|hyperbolic manifold]] rather than in $\mathbb{R}^d$. The [[final-project]] pipeline uses a **fully hyperbolic neural network (FHNN)** following Ramirez et al. 2025 (IEEE JBHI; [[ramirez-2025-fhnn-aging]]), the consortium's own methods paper. Every operation stays on the Lorentz manifold rather than detouring through tangent space.

## FHNN components (from the sources)
1. **Hyperbolic linear transformation:** the analogue of a fully connected layer, defined with Lorentzian geometry.
2. **Hyperbolic nonlinearity:** applied *within* the manifold, not in a tangent space.
3. **Graph-structure integration:** the adjacency matrix aggregates each node's neighbours, as in message passing.
4. **Decoder and loss:** a **Fermi–Dirac decoder** turns hyperbolic distance into an edge probability, and a **margin loss** is minimized. The training task is [[link-prediction]].
5. **Readout:** after training, take each node's radius, average within 8 functional subnetworks ([[functional-subnetwork-definitions]]), and pass the result to a separate shallow classifier. **The network is never trained on the clinical label.**

## Lineage *(background)*

| Model | Year | Idea |
|---|---|---|
| Poincaré embeddings (Nickel & Kiela) | 2017 | Shallow embedding of a hierarchy, Riemannian SGD |
| HNN (Ganea, Bécigneul, Hofmann) | 2018 | Möbius-gyrovector versions of linear layers, RNNs, MLR |
| HGCN (Chami, Ying, Ré, Leskovec) | 2019 | GCN where each layer does log map → Euclidean op → exp map; learnable curvature per layer |
| HyboNet / "Fully Hyperbolic NNs" (Chen et al.) | 2021–22 | Lorentz linear layer acts directly on the hyperboloid, with no tangent-space round trip |
| Xu et al. MG2G for MEG in MCI ([[xu-2021-mg2g-meg-ad]]) | 2021 | Not hyperbolic: each region becomes a Gaussian (mean + variance), trained label-free. The same group's step before the hyperbolic papers |
| Baker et al. HGCN for MEG in SCD ([[baker-2024-hyperbolic-meg-scd]]) | 2024 | First hyperbolic MEG embedding; Fréchet-mean aggregation, PLV-weighted MSE loss, learned curvature beats fixed; MAP 0.952 at D = 3 vs Euclidean GCN 0.702. 8 subnetwork radii: AUC 0.77 vs 0.68 for 4005 PLV values |
| Ramirez et al. FHNN for MEG aging ([[ramirez-2025-fhnn-aging]]) | 2025 | Applies the fully hyperbolic idea to MEG brain graphs (360 → 24 → 3, test AUC 0.895). Radius rises with age in 18 of 22 subnetworks. Radius beats 8 graph measures for age MAE, but by only 0.46–0.92 against degree |

## Formulas (from [[net-sci-pd-eeg-fhnn]], sign conventions corrected)
Curvature $K<0$, Lorentz product $\langle x,y\rangle_L=-x_0y_0+\sum_i x_iy_i$, norm $\|z\|_L=\sqrt{|\langle z,z\rangle_L|}$.
- **Manifold and distance:** $\mathcal L^d_K=\{x:\langle x,x\rangle_L=1/K,\ x_0>0\}$, $\ d_K(x,y)=\tfrac{1}{\sqrt{|K|}}\operatorname{arcosh}(K\langle x,y\rangle_L)$. The source writes $-1/K$ and $-K$, which is a sign slip.
- **Fully hyperbolic linear layer (HL):**
  $$y=\begin{bmatrix}\sqrt{\|\phi(Wx+b)\|_2^2-1/K}\\ \phi(Wx+b)\end{bmatrix},\qquad \phi(Wx+b)=\lambda\,\sigma(Wx+b)+\frac{\mathrm{Dropout}(Wx)}{\|\mathrm{Dropout}(Wx)\|_2}$$
  The space part is a learned map, and the time coordinate is solved so the output lands on the hyperboloid. **No tangent-space round trip** is needed.
- **Aggregation (Lorentz centroid):** $\mu=\dfrac{\sum_j v_jx_j}{\sqrt{|K|}\,\big\|\sum_j v_jx_j\big\|_L}$, and $\mathrm{AGG}(A,y)=\dfrac{Ay}{\sqrt{|K|}\,\|Ay\|_L}$ row-wise. This is the graph "convolution": a weighted neighbour mean, renormalized back onto the manifold. The source's denominator puts the square root over the norm too; corrected here *(background check)*.
- **Fermi–Dirac decoder:** $p\big((i,j)\in E\big)=\big[\exp\big((d_K(x_i,x_j)^2-r)/t\big)+1\big]^{-1}$, with a **learnable** radius $r$ and temperature $t>0$.
- **Margin ranking loss:** $\mathcal L=\sum_{(i,j)\in\mathcal E^+}\sum_{(u,v)\in\mathcal E^-}\max\big(0,\,m+d_K(h_i,h_j)^2-d_K(h_u,h_v)^2\big)$. This is close kin to the **triplet loss** in [[siamese-networks-and-face-recognition|FaceNet]].
- **Optimization:** RiemannianAdam (geoopt-style), which keeps parameters on the manifold.

## A concrete, working configuration ([[net-sci-pd-eeg-fhnn]])
- HyboNet config: `LorentzGraphConvolution` 100 → 24 → $d$ with `LorentzAgg`. **One-hot parcel features.** 2527 parameters in total.
- **One shared model across subjects** per connectivity estimator. Edges and 1:1 negatives are pooled over subjects.
- RiemannianAdam lr 0.05, weight decay 1e-3, gradient clipping 0.1, ≤ 150 epochs, early stopping with patience 50, fixed seed.
- Graphs: per-subject top-5% proportional threshold, binarized.
- Subject-level 70/20/10 split, so test edges come from **unseen subjects** (inductive).
- Downstream: concatenated node coordinates ($N d_H$ features), alone or with raw edges, fed to a Random Forest.

## Code
`fhnn_vci_public` offers Shallow, MLP, GCN, GAT, HNN, HGCN and HyboNet behind one link-prediction loop. Defaults and known bugs: [[fhnn-vci-code]]. Ramirez's grid-search best was lr 0.025, dropout 0.25, clip 0.1, with 360 → 24 → 3 layers.

How the code differs from the formulas above (read 2026-11-25):
- **Curvature is fixed at $K=-1$** for HyboNet. The `Lorentz` manifold has k = 1 built in, so the `--c` flag has no effect.
- **Distance in the decoder** is the squared *Lorentzian* distance $-2-2\langle x,y\rangle_L$, not the squared geodesic $d_K^2$. It is monotone in $d_K$ but grows like $e^{d}$.
- **Fermi–Dirac $r=2$, $t=1$ are fixed**, not learned.
- **HL layer:** the time coordinate is $\sigma(\cdot)\,e^{s}+1.1$ with a learnable scale $s$, and the space part is rescaled to lie on the hyperboloid. This is a variant of the $\lambda\sigma(\cdot)$ form above.
- **Aggregation:** sparse $\hat A y$ with $\hat A$ = row-normalized $A+I$, divided by $\|\hat A y\|_L$. This is the Lorentz centroid with $K=-1$.
- **Loss:** a hinge on Fermi–Dirac probabilities, $\max(0, m-p^+ + p^-)$, averaged together with a constant $m$ term. It is not a hinge on distances. With $m = 2$ the hinge is never inactive.
- **Input:** one-hot IDs, lifted by prepending a zero time coordinate and applying `expmap0`, giving a 91-d input for 90 nodes.

## Relation to course material
- A GCN layer is a [[convolutional-layer]] generalized from grids to graphs. HGCN/FHNN then change the space the features live in.
- Link-prediction training is self-supervised, like word2vec's negative sampling ([[word-embeddings]]) and masked autoencoding ([[autoencoders]]).
- A two-stage pipeline (self-supervised encoder → frozen features → linear classifier) is the **linear-probe** form of [[transfer-learning]].

## Open questions for the project
- The VCI report does not say whether it used the same configuration as the net-sci project (shared encoder, one-hot features). The VCI code ([[fhnn-vci-code]]) does use a shared encoder and one-hot features, and its one saved run uses dim 3. Whether the report's results came from that run is **unconfirmed**.
- Two readouts are in use: VCI averages radii within 8 subnetworks (8 features), while net-sci concatenates all coordinates ($N d_H$ features). The first is interpretable and the second keeps more information.
- Does the radius beat **degree**? Does the hyperbolic encoder beat the same GNN in Euclidean space (HGCN with curvature → 0, or GCN)?
- Thresholding at the global 95th percentile makes edge density vary per subject, which may drive the radii.

## Related
[[hyperbolic-geometry]] · [[graph-neural-networks]] · [[link-prediction]] · [[brain-network-graph-metrics]] · [[final-project]]

## Sources
[[vci-meg-report-draft]] · [[vci-aazhang-talk-outline]] · [[net-sci-pd-eeg-fhnn]]
