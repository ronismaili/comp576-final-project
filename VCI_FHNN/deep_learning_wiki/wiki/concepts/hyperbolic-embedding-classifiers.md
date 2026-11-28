---
title: Classifying Subjects from Hyperbolic Embeddings
type: concept
sources: [fhnn-vci-code, baker-2024-hyperbolic-meg-scd, ramirez-2025-fhnn-aging]
tags: [hyperbolic, classification, svm, kernels, random-forest, final-project]
updated: 2026-11-25
---

# Classifying Subjects from Hyperbolic Embeddings

Which conventional classifier to put on top of frozen FHNN embeddings for Aim 2 of the [[final-project]]. The key fact is the shape of the input: **one subject is 90 points on the hyperboloid** (one per AAL region), not one point. With the published setting `dim = 3`, each point lies on a 2-D hyperbolic plane, so a subject is a point in the product space $(\mathbb H^2)^{90}$. Most "hyperbolic classifiers" in the literature classify **single points**, so they do not fit directly. The recommendation below is a **geodesic Laplacian-kernel SVM** for the coordinates, which uses exact hyperbolic distances and plugs into scikit-learn. Radii with a random forest stay as the interpretable model the proposal already promises. Everything here is *(background)*: no lecture covers it.

## Why not a plain RBF-SVM on raw coordinates
The proposal feeds "concatenated coordinates" to an RBF-SVM. Raw Lorentz coordinates are ambient $\mathbb R^{d+1}$ vectors. Euclidean distance between them distorts hyperbolic distance badly away from the origin, which is exactly where the peripheral (non-hub) regions sit. A **Gaussian** kernel on the true geodesic distance is not a fix either: it is positive definite for all bandwidths only on flat spaces (Feragen et al., CVPR 2015).

## Options, ranked for this project

| Rank | Method | Input | Why | Cost |
|---|---|---|---|---|
| **1** | **SVM with a geodesic Laplacian kernel** on the product distance | All 90 points | Uses exact hyperbolic distances. The kernel is provably valid (below). `SVC(kernel="precomputed")` | ★★ |
| 2 | **Tangent space at the origin** (`logmap0`) + L2 logistic regression / linear SVM / RF | All 90 points → 90 × 2 tangent vectors | Flattens around the origin, where the hubs sit. Any sklearn model. Coefficients map back to regions | ★ |
| 3 | **Radii** (`dist0`) + RF | 90 scalars | The proposal's feature. The radius is the norm of the tangent vector, so it is the rotation-free part of option 2 | ★ |
| stretch | Product-space random forest (Chlenski et al., ICML 2025) | All 90 points as $(\mathbb H^2)^{90}$ | The only native hyperbolic method found that handles a product of many hyperbolic components | ★★★ |
| no | Hyperbolic SVM (Cho et al., AISTATS 2019; convex relaxation, Yang et al., TMLR 2025), HoroRF (Doorenbos et al., TMLR 2024), HyperDT | **One** point per sample | They would need one point per subject (for example the centroid of the 90 regions), which throws away the regional structure the radii carry | — |

No benchmark compares these on brain graphs at n ≈ 50. **Which works best is an empirical question**, so pre-register one primary model ([[final-project-study-design]]) and treat the rest as exploratory.

## Option 1: the geodesic Laplacian-kernel SVM
For subjects $s,t$ with region embeddings $z^{(s)}_i, z^{(t)}_i$, sum the geodesic distances over the 90 regions, then exponentiate:
$$D(s,t)=\sum_{i=1}^{90} d_{\mathbb H}\big(z^{(s)}_i,z^{(t)}_i\big),\qquad k(s,t)=\exp\!\big(-\lambda\,D(s,t)\big).$$
- **Why it is a valid kernel.** Hyperbolic geodesic distance is conditionally negative definite (CND), so its Laplacian kernel $e^{-\lambda d}$ is positive definite for every $\lambda>0$ (Feragen et al. 2015). $k(s,t)=\prod_i e^{-\lambda d_i}$ is a product of PD kernels, so it is PD too. A Gaussian ($d^2$) version has no such guarantee.
- **Why the coordinates are comparable across subjects.** FHNN is one shared encoder applied to every subject with the same one-hot inputs, so all subjects (inside one fold) share one coordinate frame. Region $i$ of subject $s$ and region $i$ of subject $t$ can be compared directly.
- **Tuning:** scale $D$ by its median over training pairs, then pick $\lambda\in\{0.1,0.3,1,3,10\}$ and $C\in\{0.1,1,10\}$ by inner CV. `class_weight="balanced"`.
- Alternatives: the hyperbolic tangent, RBF, Laplace and binomial kernels of Fang, Harandi & Petersson (ICCV 2021).

## Option 2: tangent space at the origin
`logmap0` maps each point to a vector in the flat tangent plane at the origin. The length of that vector is the point's radius (its distance to the origin), and its direction is the point's angle. With `dim = 3`, concatenating the 90 regions gives 180 Euclidean features, ready for any scikit-learn model. Distortion grows with distance from the origin, so this is less faithful than option 1 for peripheral regions. Centring at each region's training-fold centroid instead of the origin (Pennec-style tangent PCA) reduces the distortion, at the cost of one more step that must stay inside the fold.

## What needs downloading
Options 1–3 need **nothing new**. The FHNN conda environment (`fhnn_vci_public/environment.yml`, checked 2026-11-25) already has Python 3.10, PyTorch 2.5.1 (CPU), geoopt 0.5.0, scikit-learn 1.7.0 and NumPy 1.26.4. The geometry (`cdist`, `dist0`, `logmap0`) is in the repo's `manifolds/`. Only the stretch and rejected methods need outside code: HoroRF, hsvm-relax, hyplinear (MATLAB) and the Chlenski product-space RF.

## Code sketch *(not run on project data)*
Use the manifold object from [[fhnn-vci-code]] (`manifolds/lorentz.py`; geoopt convention $\langle x,x\rangle_{\mathcal L}=-k$, $k>0$), so the geometry matches training exactly.

```python
import numpy as np, torch
from sklearn.svm import SVC

# Z: (n_subjects, 90, d+1) Lorentz embeddings from ONE frozen FHNN encoder (one fold)
def product_dist(Za, Zb, manifold):
    # sum over regions of geodesic distance between subjects a and b -> (na, nb)
    D = 0.0
    for i in range(Za.shape[1]):
        D = D + manifold.cdist(Za[:, i, :], Zb[:, i, :])      # (na, nb) per region
    return D.detach().cpu().numpy()

D_tr = product_dist(Z[tr], Z[tr], manifold)
D_te = product_dist(Z[te], Z[tr], manifold)
scale = np.median(D_tr[np.triu_indices_from(D_tr, 1)])
lam = 1.0                                                    # tune in inner CV
svm = SVC(kernel="precomputed", C=1.0, class_weight="balanced")
svm.fit(np.exp(-lam * D_tr / scale), y[tr])
pred = svm.predict(np.exp(-lam * D_te / scale))

# Option 2 / 3 features
T = manifold.logmap0(Z)[..., 1:].reshape(len(Z), -1)        # tangent features (time coordinate is 0)
R = manifold.dist0(Z)                                        # (n, 90) radii
```
Checked 2026-11-25: `lmath.cdist` returns `acosh(-<x,y>_L)` and **ignores `k`**, so it is the true geodesic distance only for $k=1$ (curvature $-1$, the primary setting). If curvature is learned or changed, use $\sqrt{k}\,\operatorname{acosh}(-\langle x,y\rangle_{\mathcal L}/k)$ instead. `dist0` does divide by `k`, but it omits the $\sqrt{k}$ factor, so it too is exact only for $k=1$.

## Related
[[hyperbolic-geometry]] · [[hyperbolic-neural-networks]] · [[final-project-study-design]] · [[final-project-proposal]] · [[small-sample-evaluation]] · [[link-prediction]]

## Sources
[[fhnn-vci-code]] · [[baker-2024-hyperbolic-meg-scd]] · [[ramirez-2025-fhnn-aging]]
External (verified 2026-11-25): Feragen, Lauze & Hauberg, "Geodesic Exponential Kernels", CVPR 2015 (arXiv 1411.0296) · Fang, Harandi & Petersson, "Kernel Methods in Hyperbolic Spaces", ICCV 2021 · Cho et al., "Large-Margin Classification in Hyperbolic Space", AISTATS 2019 (MATLAB code: github.com/hhcho/hyplinear) · Yang, Liu & Pehlevan, convex-relaxation HSVM, TMLR 2025 (github.com/yangshengaa/hsvm-relax) · Doorenbos et al., "Hyperbolic Random Forests", TMLR 2024 (github.com/LarsDoorenbos/HoroRF) · Chlenski et al., "Mixed-curvature decision trees and random forests", ICML 2025 (PMLR 267).
