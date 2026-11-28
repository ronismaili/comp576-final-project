---
title: "Implementation: Conda Environment vci-fhnn"
type: implementation
sources: [fhnn-vci-code]
tags: [final-project, implementation, environment]
updated: 2026-11-25
---

# Implementation: Conda Environment `vci-fhnn`

All project code runs in the Windows conda env **`vci-fhnn`**, created on 2026-11-25 from `VCI_FHNN/fhnn_vci_public/environment_576.yml`. Its core versions match the older `fhnn` env that the original code ran with. Part of [[impl-overview]].

## Contents

| Package | Version | Why |
|---|---|---|
| Python | 3.10.22 | Same minor version as the original env |
| torch | 2.5.1 (CPU) | The original code; Windows PyPI wheels are CPU only |
| geoopt | 0.5.0 | `RiemannianAdam`, Lorentz manifold |
| NumPy / SciPy | 1.26.4 / 1.10.1 | As in the original env |
| scikit-learn | 1.7.0 | Metrics, folds, Aim 2 classifiers |
| pandas | 2.3.0 | Tables |
| statsmodels | 0.15.0 | Holm correction |
| neuroHarmonize (+ neuroCombat) | 2.5.2 | ComBat site harmonization (alternative H3) |
| matplotlib, seaborn, networkx, pyyaml, tqdm, ipykernel | — | Figures, config, notebooks |

Left out: `gensim` and `apex`; only unused modules import them. Not installed: TabPFN (alternative C10).

## Use
- Rebuild: `conda env create -f environment_576.yml`.
- Run: `conda run -n vci-fhnn python <script>`. Python with `-I` is fine for quick checks.
- A process started with `python.exe` directly (not activated) has no conda DLL folders on `PATH`. Child processes that import torch then crash with exit code 0xC06D007E. `run_sweep.py` adds these folders for its children ([[impl-aim1-sweep]]).

## Checks (2026-11-25)
All imports work. The FHNN `Lorentz` manifold keeps points on the hyperboloid (error ≈ 1e-15 in float64), `dist0` equals the tangent norm, `logmap0` inverts `expmap0`, and `cdist` is symmetric. A neuroHarmonize learn/apply round trip removed a synthetic site shift (1.00 → 0.01).

## Related
[[impl-overview]] · [[fhnn-vci-code]] · [[final-project-implementation-plan]]

## Sources
[[fhnn-vci-code]]
