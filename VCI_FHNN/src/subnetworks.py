"""Baker et al. 2024 functional subnetworks on AAL-90, and subnetwork features from the Aim 2 embeddings.

Map: Baker 2024 Supplementary Material, transcribed on the wiki page `functional-subnetwork-definitions`.
8 subnetworks, both hemispheres of each named region, overlap allowed (52 distinct ROIs, 38 in no subnetwork).
SN uses the supplement's list (6 regions = 12 ROIs; the main text says 10 ROIs, an unresolved discrepancy).
Names are the long AAL names of data/interim/roi_labels.txt ("Left <name>" / "Right <name>", AAL1 order).
No label enters the map, so it cannot leak labels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SUBNETWORKS = {
    "pDMN": ["Cingulate gyrus, Posterior part", "Hippocampus", "Parahippocampus", "Angular gyrus", "Precuneus"],
    "aDMN": ["Superior Frontal gyrus, Medial", "Superior Frontal gyrus, Medial Orbital", "Cingulate gyrus, Anterior part"],
    "DAN": ["Precentral gyrus", "Inferior Parietal gyrus", "Superior Parietal gyrus"],
    "FPN": ["Inferior Frontal gyrus, Triangular", "Superior Occipital lobe", "Inferior Parietal gyrus",
            "Supramarginal gyrus", "Angular gyrus"],
    "VN": ["Calcarine fissure and surrounding cortex", "Cuneus", "Lingual gyrus", "Middle Occipital lobe",
           "Inferior Occipital lobe"],
    "VAN": ["Precentral gyrus", "Inferior Frontal gyrus, Opercular", "Inferior Frontal gyrus, Triangular", "Insula",
            "Supramarginal gyrus", "Angular gyrus", "Middle temporal gyrus"],
    "SN": ["Inferior Frontal gyrus, Orbital", "Olfactory cortex", "Cingulate gyrus, Anterior part", "Hippocampus",
           "Parahippocampus", "Amygdala"],
    "SMN": ["Supplementary Motor area"],
}
FEATURE_SETS = ("all", "subnet_means", "subnet_regions")


def subnetwork_indices(roi_file: Path) -> dict[str, np.ndarray]:
    """{subnetwork: sorted 0-based ROI indices}. Each region name must match exactly one Left and one Right ROI."""
    labs = [l.strip() for l in roi_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = {}
    for net, names in SUBNETWORKS.items():
        idx = []
        for nm in names:
            hits = [i for i, l in enumerate(labs) if l in (f"Left {nm}", f"Right {nm}")]
            if len(hits) != 2:
                raise ValueError(f"{net}: '{nm}' matches {len(hits)} ROIs, expected 2 (left and right)")
            idx += hits
        out[net] = np.array(sorted(idx))
    union = np.unique(np.concatenate(list(out.values())))
    if len(union) != 52:
        raise ValueError(f"the subnetworks cover {len(union)} ROIs, expected 52")
    return out


def lorentz_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Geodesic distance on the hyperboloid (curvature -1): arccosh(-<a,b>_L), elementwise over the last axis."""
    inner = -a[..., 0] * b[..., 0] + (a[..., 1:] * b[..., 1:]).sum(-1)
    return np.arccosh(np.clip(-inner, 1.0, None))


def subject_region_dist(Z: np.ndarray) -> np.ndarray:
    """(n, n, R) geodesic distance between the same region of two subjects. Z: (n, R, 3)."""
    return lorentz_dist(Z[:, None], Z[None, :])


def make_features(radii: np.ndarray, tangent: np.ndarray, Z: np.ndarray, nets: dict[str, np.ndarray],
                  mode: str) -> dict:
    """Features of one encoder for the Aim 2 models (keys radii, tangent, D, as in aim2_classify.py).

    radii (n, 90), tangent (n, 180, region-major), Z (n, 90, 3).
    subnet_means:   radii   = mean radius of each subnetwork (n, 8)
                    tangent = mean tangent vector of each subnetwork (n, 16)
                    D       = sum over subnetworks of the mean geodesic distance over the subnetwork's regions
    subnet_regions: radii, tangent and D restricted to the 52 ROIs that are in at least one subnetwork
    """
    n = radii.shape[0]
    tan3 = tangent.reshape(n, -1, 2)
    if mode == "subnet_regions":
        u = np.unique(np.concatenate(list(nets.values())))
        return {"radii": radii[:, u], "tangent": tan3[:, u].reshape(n, -1),
                "D": subject_region_dist(Z[:, u]).sum(-1)}
    if mode == "subnet_means":
        dr = subject_region_dist(Z)
        return {"radii": np.stack([radii[:, ix].mean(1) for ix in nets.values()], 1),
                "tangent": np.concatenate([tan3[:, ix].mean(1) for ix in nets.values()], 1),
                "D": sum(dr[..., ix].mean(-1) for ix in nets.values())}
    raise ValueError(mode)
