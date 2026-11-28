---
title: Functional Subnetwork Definitions (AAL-90 → 8 subnetworks)
type: concept
sources: [baker-2024-hyperbolic-meg-scd, ramirez-2025-fhnn-aging, vci-meg-report-draft, yu-2015-svci-fmri-small-world]
tags: [final-project, subnetworks, aal, parcellation, readout, node-radius, meg]
updated: 2026-11-27
---

# Functional Subnetwork Definitions

The FHNN readout of the [[final-project]] averages the node radius over **8 functional subnetworks** (pDMN, aDMN, DAN, FPN, VN, VAN, SN, SMN). These 8 names come from [[baker-2024-hyperbolic-meg-scd]]. This page gives Baker's full AAL-90 → subnetwork map, as its one-page Supplementary Material states it. It also gives the assignment method and the problems found on reading. The main finding: **subnetworks can share regions**. The 8 subnetworks contain **52 distinct AAL regions, not 68**. The figure 68 counts memberships, and 38 regions are in no subnetwork. The earlier wiki pages said "68 of 90, 22 unassigned". That reading was wrong and is now corrected.

Raw: `raw/Baker et al. - 2024 - Supplementary.pdf` (1 page). The MarkItDown text (`raw/md/baker-2024-supplementary.md`) mixes the two columns, so the page was read from a rendered image.

## Assignment method (supplement, Section I)
- Baker et al. took the 8 subnetworks from 4 functional studies: Shirer 2011 (*Cereb. Cortex*), Boveroux 2010 (*Anesthesiology*), He 2007 (*Neuron*), Janes 2010 (*Neuropsychopharmacology*). The main paper cites them as refs. 33–36.
- Each subnetwork has **2 to 14 functional ROIs**, each given by its 3D centre coordinate. The supplement does not list these coordinates.
- For each source $A_k$ inside AAL region $A$, the method computes the distance to each functional-ROI centre $C_{F_j}$ of subnetwork $F$. The inclusion score is:

$$P_{A,F} = \frac{1}{N_A}\sum_{k=1}^{N_A}\sum_{j=1}^{N_F} \mathbb{1}\left[\mathrm{dist}(C_{A_k}, C_{F_j}) < r\right]$$

- $r$ = **1.5 cm**. Region $A$ goes to subnetwork $F$ if $P_{A,F} > t$, with $t$ = **0.3**. In words: more than 30% of the sources in $A$ lie within 1.5 cm of some functional ROI of $F$.
- **A region can be in more than one subnetwork.**
- $t$ was set by judgment: it kept the subnetworks to a reasonable size and put the "known" regions in the expected subnetworks. No data-driven criterion is given. No clinical labels enter the method, so the map does not leak labels.
- The sources are presumably the 1220 points of Baker's 1 cm MNI grid (main paper). The supplement says only "each source located within an anatomical ROI".
- The map is **symmetric**: each named region enters in both hemispheres.

## The map, by subnetwork

| Subnetwork | Regions as named in the supplement | AAL labels *(background)* | ROIs (×2 hemispheres) | Main text |
|---|---|---|---|---|
| pDMN, posterior default mode | cingulate gyrus – posterior part; hippocampus; parahippocampus; angular gyrus; precuneus | Cingulum_Post, Hippocampus, ParaHippocampal, Angular, Precuneus | 10 | 10 |
| aDMN, anterior default mode | superior frontal gyrus – medial; superior frontal gyrus – medial orbital; cingulate gyrus – anterior part | Frontal_Sup_Medial, Frontal_Med_Orb, Cingulum_Ant | 6 | 6 |
| DAN, dorsal attention | precentral gyrus; inferior parietal gyrus; superior parietal gyrus | Precentral, Parietal_Inf, Parietal_Sup | 6 | 6 |
| FPN, fronto-parietal | inferior frontal gyrus – triangular; superior occipital lobe; inferior parietal gyrus; supramarginal gyrus; angular gyrus | Frontal_Inf_Tri, Occipital_Sup, Parietal_Inf, SupraMarginal, Angular | 10 | 10 |
| VN, visual | calcarine fissure; cuneus; lingual gyrus; middle occipital lobe; inferior occipital lobe | Calcarine, Cuneus, Lingual, Occipital_Mid, Occipital_Inf | 10 | 10 |
| VAN, ventral attention | precentral gyrus; inferior frontal gyrus – opercular; inferior frontal gyrus – triangular; insula; supramarginal gyrus; angular gyrus; middle temporal gyrus | Precentral, Frontal_Inf_Oper, Frontal_Inf_Tri, Insula, SupraMarginal, Angular, Temporal_Mid | 14 | 14 |
| SN, salience | inferior frontal gyrus – orbital; olfactory cortex; cingulate gyrus – anterior part; hippocampus; parahippocampus; amygdala | Frontal_Inf_Orb, Olfactory, Cingulum_Ant, Hippocampus, ParaHippocampal, Amygdala | **12** | **10** |
| SMN, sensorimotor | supplementary motor area | Supp_Motor_Area | 2 | 2 |
| **Sum of memberships** | | | **70** | **68** |

- The AAL labels are the standard AAL1 names (Tzourio-Mazoyer et al. 2002) that match the supplement's long names *(background)*.
- The supplement counts agree with the main text for 7 of the 8 subnetworks. **SN does not agree:** the supplement names 6 regions (12 ROIs), but the main text says 10 ROIs. One of the two is wrong. The `hyperBrain` repository may settle it *(not checked)*.

## The map, by AAL region

Indices follow the standard AAL1 order, left = odd, right = even *(background)*. **Check this order against the VCI ROI order before use.** The VCI matrices may use a different order.

| AAL # (L/R) | AAL label | Subnetworks |
|---|---|---|
| 1/2 | Precentral | DAN, VAN |
| 3/4 | Frontal_Sup | — |
| 5/6 | Frontal_Sup_Orb | — |
| 7/8 | Frontal_Mid | — |
| 9/10 | Frontal_Mid_Orb | — |
| 11/12 | Frontal_Inf_Oper | VAN |
| 13/14 | Frontal_Inf_Tri | FPN, VAN |
| 15/16 | Frontal_Inf_Orb | SN |
| 17/18 | Rolandic_Oper | — |
| 19/20 | Supp_Motor_Area | SMN |
| 21/22 | Olfactory | SN |
| 23/24 | Frontal_Sup_Medial | aDMN |
| 25/26 | Frontal_Med_Orb | aDMN |
| 27/28 | Rectus | — |
| 29/30 | Insula | VAN |
| 31/32 | Cingulum_Ant | aDMN, SN |
| 33/34 | Cingulum_Mid | — |
| 35/36 | Cingulum_Post | pDMN |
| 37/38 | Hippocampus | pDMN, SN |
| 39/40 | ParaHippocampal | pDMN, SN |
| 41/42 | Amygdala | SN |
| 43/44 | Calcarine | VN |
| 45/46 | Cuneus | VN |
| 47/48 | Lingual | VN |
| 49/50 | Occipital_Sup | FPN |
| 51/52 | Occipital_Mid | VN |
| 53/54 | Occipital_Inf | VN |
| 55/56 | Fusiform | — |
| 57/58 | Postcentral | — |
| 59/60 | Parietal_Sup | DAN |
| 61/62 | Parietal_Inf | DAN, FPN |
| 63/64 | SupraMarginal | FPN, VAN |
| 65/66 | Angular | pDMN, FPN, VAN |
| 67/68 | Precuneus | pDMN |
| 69/70 | Paracentral_Lobule | — |
| 71/72 | Caudate | — |
| 73/74 | Putamen | — |
| 75/76 | Pallidum | — |
| 77/78 | Thalamus | — |
| 79/80 | Heschl | — |
| 81/82 | Temporal_Sup | — |
| 83/84 | Temporal_Pole_Sup | — |
| 85/86 | Temporal_Mid | VAN |
| 87/88 | Temporal_Pole_Mid | — |
| 89/90 | Temporal_Inf | — |

**Counts** *(own count from the supplement)*:
- **26 regions per hemisphere = 52 ROIs** are in at least one subnetwork.
- **8 regions per hemisphere = 16 ROIs** are in two or more subnetworks: Precentral, Frontal_Inf_Tri, Cingulum_Ant, Hippocampus, ParaHippocampal, Parietal_Inf, SupraMarginal (2 each), and Angular (3).
- **19 regions per hemisphere = 38 ROIs** are in no subnetwork. This matches the many "No Network" points in Baker's Figs. 1(d) and 4, but those figures cannot be counted exactly.

### As code
A direct transcription of the table above, by AAL label. It uses the supplement's SN list (6 regions). It is not yet tested against any VCI file.

```python
BAKER_SUBNETWORKS = {
    "pDMN": ["Cingulum_Post", "Hippocampus", "ParaHippocampal", "Angular", "Precuneus"],
    "aDMN": ["Frontal_Sup_Medial", "Frontal_Med_Orb", "Cingulum_Ant"],
    "DAN":  ["Precentral", "Parietal_Inf", "Parietal_Sup"],
    "FPN":  ["Frontal_Inf_Tri", "Occipital_Sup", "Parietal_Inf", "SupraMarginal", "Angular"],
    "VN":   ["Calcarine", "Cuneus", "Lingual", "Occipital_Mid", "Occipital_Inf"],
    "VAN":  ["Precentral", "Frontal_Inf_Oper", "Frontal_Inf_Tri", "Insula",
             "SupraMarginal", "Angular", "Temporal_Mid"],
    "SN":   ["Frontal_Inf_Orb", "Olfactory", "Cingulum_Ant", "Hippocampus",
             "ParaHippocampal", "Amygdala"],
    "SMN":  ["Supp_Motor_Area"],
}  # each label means both _L and _R
```

## Problems found on reading
- **Overlap.** Shared regions make the 8 subnetwork means correlated. Angular enters pDMN, FPN and VAN. DAN and VAN share Precentral. DAN and FPN share Parietal_Inf. Correlated features matter for a linear classifier and for the FDR across 8 tests in Baker's ANCOVA *(own reading)*.
- **42% of the regions are not used.** The unassigned regions are: dorsolateral and orbital frontal (Frontal_Sup, Frontal_Mid and their orbital parts, Rectus), Rolandic_Oper, Cingulum_Mid, Fusiform, Postcentral, Paracentral_Lobule, all of the subcortical regions (Caudate, Putamen, Pallidum, Thalamus), Heschl, and most of the temporal lobe (Temporal_Sup, both temporal poles, Temporal_Inf).
- **SMN has only one region (2 ROIs).** Precentral goes to DAN and VAN, and Postcentral to none. So "SMN" is in fact the SMA, and its mean radius is the mean of 2 values, which is likely noisier than the other means.
- **The formula and the text differ a little.** The text says "the percentage of all nodes in A that are near *any* ROI in F". The double sum counts a source once for *each* functional ROI within $r$. If two functional ROIs of $F$ are less than 3 cm apart, one source can count twice, and $P_{A,F}$ can be more than 1 *(own reading)*.
- **The functional-ROI coordinates are not given.** Without them, the method cannot be run again on another grid. Only the final map can be reused.
- The supplement's sentence on $t$ is missing a word ("limited all subnetworks to a reasonable [size]").

## Other subnetwork definitions in this wiki

| Source | Atlas | Grouping | Overlap | Coverage |
|---|---|---|---|---|
| [[baker-2024-hyperbolic-meg-scd]] (this page) | AAL-90 | 8 functional subnetworks by spatial proximity | Yes | 52 of 90 |
| [[ramirez-2025-fhnn-aging]] | HCP-MMP1, 360 | 22 subnetworks of Glasser et al. | No *(background)* | All 360 *(background)* |
| [[net-sci-pd-eeg-fhnn]] | Schaefer-100 | Yeo-7 labels inside the atlas | No | All 100 |
| [[vci-meg-report-draft]] | AAL-90 | Uses Baker's 8 names; the map is not stated | ? | ? |
| [[yu-2015-svci-fmri-small-world]] | AAL-90 | No grouping; regional results only | — | — |

The VCI report also uses "6 anatomical networks" for Approach 1. That grouping is not stated either ([[vci-meg-report-draft]]).

## What this means for the final project
- **Check which map the VCI pipeline used.** If it used Baker's map, the 8 radius features come from 52 ROIs, and 8 regions enter more than one mean. `fhnn_vci_public/utils/constants_utils.py` holds the subnetwork maps for Cam-CAN ([[fhnn-vci-code]]). Whether it also holds an AAL map has not been checked.
- **VCI-relevant regions are missing.** Yu 2015 found SVCI effects in Cingulum_Mid, Temporal_Sup, the temporal pole, Postcentral, Paracentral_Lobule, Putamen and Pallidum. All of these are in no Baker subnetwork. Yu is fMRI, and MEG beamformers are weak for deep sources such as the putamen *(background)*. But the cortical regions in that list are lost from the 8-feature readout only because of the map.
- **Options for the readout** (not decisions, for the team):
  1. Use Baker's map as it is, so the results compare directly with Baker. Report 52/90 and the overlap.
  2. Add a 9th feature, the mean radius of the 38 unassigned ROIs, or lobe means for them.
  3. Use the 90 per-region radii with regularization. [[project-readme]] already lists this feature set.
  4. Re-parcellate into Schaefer-100 and use the Yeo-7 labels, which cover all regions with no overlap. This needs new source data ([[meg-functional-connectivity]]).
- Before any option, settle the SN count (10 vs 12) and the AAL index order.
- **Used in Aim 2 (2026-11-27).** The AAL index order is settled: the VCI `roi_labels.txt` is the standard AAL1 order, left and right alternating, and all 26 region names match one left and one right ROI. The VCI code has no AAL map of its own (`constants_utils.py` holds only the 22 HCP subnetworks). Options 1 (subnetwork means) and a variant of 3 (the per-region features of the 52 subnetwork ROIs) were run with the supplement's SN list (12 ROIs); the SN count is still open. Code: `src/subnetworks.py`. Results: [[results-aim2-subnetworks]].

## Related
[[baker-2024-hyperbolic-meg-scd]] · [[meg-functional-connectivity]] · [[hyperbolic-neural-networks]] · [[graph-neural-networks]] · [[brain-network-graph-metrics]] · [[yu-2015-svci-fmri-small-world]] · [[fhnn-vci-code]] · [[final-project-implementation-plan]] · [[final-project]]

## Sources
[[baker-2024-hyperbolic-meg-scd]] · [[ramirez-2025-fhnn-aging]] · [[vci-meg-report-draft]] · [[yu-2015-svci-fmri-small-world]]
