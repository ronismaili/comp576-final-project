---
title: "Example Final Projects (past ELEC/COMP 576 reports and posters)"
type: source
raw: "raw/project/Final Project Examples/{Write Up, Posters}/ · raw/md/fp-example-report-{yuan,tang}.md · raw/md/fp-example-poster-{results,576,transfer,panakkal,bl44}.md"
sources: [fp-example-projects]
tags: [final-project, examples, poster, report, scope]
updated: 2026-11-16
---

# Example Final Projects

Seven past 576 projects: 2 written reports and 5 posters. They are mostly from about 2017–2019 (Inception-v3, AWS K80, one poster dated 11/18/2019). The course gives them as models of **scope and format**. They predate the current rubric ([[fp-rubric-timeline-2026]]), and **none** has a Code Availability or Group Roles section. The poster text extracts poorly, so every page was also rendered and inspected. Student names are left out on purpose; examples are labelled R1–R2 and P1–P5.

## Reports (both use the CVPR two-column template, not IEEE)

| | Topic | Team | Data | Methods | Key result | Figs/tables |
|---|---|---|---|---|---|---|
| R1 | Steering angle from dashcam video | 3 | 5 public videos (28 min); own 11k-frame Rice video | VGG-16-lite baseline → 3D-CNN + LSTM (193M params), auxiliary speed/torque targets | val error ≈ 7.26°; fails on own video; no baseline number | 8 / 0; 2 refs; 5 pp |
| R2 | Video action classification | 3 | 10-class UCF101 subset | VGG-19 frame CNN; LSTM on conv-block features (56-config grid); VAE + LSTM; saliency | CNN 61% test; LSTM/VAE did **not** beat it | 9 / 1; 7 pp; blog refs |

## Posters (all 3-column, landscape)

| | Topic | Team | Data | Methods | Result form | Notes |
|---|---|---|---|---|---|---|
| P1 | Bach-style music generation | 3 | Bach MIDI (size not given) | LSTM, GAN, 3 separate LSTMs | Text only (pitch ≈ 30%) | No abstract or plot; one method unfinished. **Weakest** |
| P2 | Portrait colourization | 2 | 2,000 / 330 images | Zhang-style CNN + foreground-mask channel | Qualitative grid vs prior method | Explicit "Novelty" list; no metric |
| P3 | Cell segmentation via Inception-v3 transfer | 3 | 32 images, then about 100× more | Frozen features → MLP; hyperparameter table | Pixel accuracy 58–60% → 71.5–80.6% | Good flowchart; failure-then-fix story |
| P4 | Flooded-road detection | 1 | ≈ 2,250 scraped images | ResNet-20/56/110, NAS CNN, VGG-16 transfer | 5-class 0.43–0.75; 2-class 0.88–0.98 | Fullest experiment ladder; error analysis |
| P5 | Imbalanced clinical classification | 2 | 1,947/15 and 1,914/86 | LSTM, ResNet-50 × 5 losses × 3 resampling schemes | F2 with error bars (best ≈ 0.18, 0.35) | Real abstract; factorial design; honest null result. **Closest analogue to our project** |

## Patterns
- **Novelty is modest:** existing architectures applied to a new dataset or framing, plus a small twist such as an input channel, loss comparison or pipeline. None invents an architecture.
- **Scope:** 1 baseline plus 2–4 alternatives, sometimes a hyperparameter grid. Small data (32 to about 3k samples). Compute ranges from a CPU or Colab to a few cloud GPUs.
- **Negative results are fine** when documented and explained (R2, P3, P5).
- **The strongest** (P5, P4, R2) have: one table or plot comparing every method under one metric against a baseline; explicit dataset sizes and class counts; a systematic grid; error analysis or interpretation; a metric suited to imbalance; conclusions that match the numbers.
- **The weakest** (P1, P2, R1): no abstract, no dataset size, qualitative-only results, blog references, unfinished training, a "best model" claimed without a number.

## Related
[[final-project-deliverables]] · [[fp-rubric-timeline-2026]] · [[final-project]] · [[small-sample-evaluation]] · [[transfer-learning]]

## Sources
[[fp-example-projects]]
