# Does the shape of "brain-map space" matter? Results in plain English

*For readers without a machine-learning background. The detailed, technical write-up is in [`RESULTS.md`](RESULTS.md); the record of the later improvement work is in [`IMPROVEMENT_LOG.md`](IMPROVEMENT_LOG.md).*

## The short version

1. We turn each patient's brain recording into a **network**: 90 brain regions (dots) joined by their 200 strongest links. We then teach an AI to place the regions on a **map** so that linked regions sit close together.
2. One family of models builds maps in **curved ("hyperbolic") space**, which in theory suits hubs and hierarchies. The **fair control** is the same task in ordinary **flat space**. If curved space really helps, it should beat flat space.
3. **It doesn't.** Flat-space AI guessed hidden links *slightly better* than curved-space AI (about 1 more correct guess per 100).
4. **Can the maps tell which patients are cognitively impaired? Not reliably.** In our main test, nothing beat chance once we corrected for trying several methods. One result is worth following up, but it is not a finding (see "The one promising result").
5. **Our best new idea** (using the "group average" of everyone's brain network as a starting guess) improved link-guessing by about 2.5 points over our flat model, but it only matches the group average itself. The AI adds nothing we can detect on top of it.

![How the study works](figures/plain/plain0_how_it_works.png)

## Plain-language glossary

| Term | What it means here |
|---|---|
| **Brain network** | 90 brain regions as dots; a link joins two regions whose activity rises and falls in step. We keep each recording's 200 strongest links. |
| **Alpha / theta rhythm** | Two brain-wave speeds we analyse separately (alpha: about 8-13 waves per second; theta: about 4-8). Theta changes are linked to cognitive decline. |
| **Embedding ("map")** | The AI gives every region coordinates (an address in a small space) so that regions linked in the network end up close together. |
| **Flat space vs curved space** | Flat = ordinary geometry (what we all know). Curved (hyperbolic) = space where there is exponentially more room far from the centre, like a tree growing outward; it is meant to suit hubs and hierarchies. |
| **Link guessing (link prediction)** | We hide 30 of a network's 200 links and ask the AI to tell the real hidden links from fake ones. |
| **Score "out of 100"** (technically ROC-AUC) | Take one real hidden link and one fake link at random: how often does the AI rank the real one higher? 50 = coin flip, 100 = perfect. |
| **Group average** | For every possible link: what fraction of the *training* patients have it. No AI, no learning, just a tally. |
| **Cognitively impaired** | MoCA score below 26. MoCA is a 30-point screening test of memory and thinking, taken 1 month and 6 months after the stroke. |
| **Balanced accuracy** (the score in part 2) | The average of "impaired patients correctly flagged" and "healthy patients correctly cleared". 50 = a coin flip, which stops a model looking good by always saying "healthy". |
| **Range of uncertainty (95% interval)** | The range the true value probably lies in, given a limited sample. Wide range = we cannot be sure. |
| **Held-out / test data** | Patients (or links) the AI never saw while learning, so the score is an honest estimate. |
| **Random start** | An AI begins with random numbers; two runs on the same data can end up slightly different. We repeat with 3 random starts to see how much this matters. |
| **Corrected for several tests** | If you try many methods, one will look good by luck. The correction raises the bar to account for how many you tried. |

## Part 1. Guessing which brain regions are linked

![Link guessing scores](figures/plain/plain1_link_guessing.png)

- A simple rule ("friends of friends") scores about 92 out of 100. Curved-space AI: about 96. **Flat-space AI: about 97.**
- Using only the group average (no AI) scores about **99**. Everyone's brain networks are very similar, so a tally across patients is hard to beat. This is an honest result; it does not mean the AI is useless, only that the task is mostly "predict the typical brain".

![Flat vs curved differences](figures/plain/plain2_flat_vs_curved.png)

**What this means:** we found no sign that curved space is better for these brain networks. The gap is small (about 1 point), but it points the other way, and it holds across both rhythms and 3 random starts. A tuned curved model closes most of the gap (flat space is ahead by only 0.4 points in theta), so we do not claim flat space is *much* better, only that curved space showed no advantage.

**Fairness notes.** The flat model's two sizes (small and large) score the same, so size is not what drives the result. We also switched off one setting that came with the original code (it squeezed all map points into a small ball), because it cost about 7 points ([figure](figures/plain/plain5_built_in_setting.png)).

### What we tried to improve the flat model

| Idea | Result |
|---|---|
| Give each region a larger address (8 numbers instead of 3) | Looked like +0.5 points on one random start; **not re-tested** on other random starts, so unconfirmed |
| Stronger "forgetting" (dropout), added to the larger address | Helped on one random start (+0.7), **did not hold up** on two more (about 0 over all three) |
| A different training score (cross-entropy loss) | About +0.3 points on one random start; **not re-tested**, so unconfirmed |
| Feed the group average in as the AI's only input | Worse (about -1.6 points), probably because it no longer knows which region is which |
| **Use the group average as a starting guess and let the AI learn only what is different about each patient** | **+2.5 points over our flat model, stable across 3 random starts**; but **no clear gain over the group average alone** (+0.2 and +0.1 points, both within noise) |
| Several other settings (learning speed, bigger network, penalties) | No gain |

**Honest reading:** the big jump comes from using information shared across patients, not from a better map. This improved model is a *different, more informed* model, so it should be shown next to the fair control, never in place of it.

## Part 2. Can the brain maps tell who is impaired?

![Predicting impairment](figures/plain/plain3_predicting_impairment.png)

We gave the AI's brain maps to four standard prediction methods and asked: from a patient's map, can we tell whether they are cognitively impaired now (1 month after stroke), or will be at 6 months?

- **Mostly no.** With 71 patients (29 impaired) and 52 patients (16 impaired), nearly every AI brain-map score sits in the grey "could be luck" zone, in both geometries.
- **After correcting for how many methods we tried, no method passed** (the smallest corrected chance-of-luck was 18% for 1 month and 33% for 6 months).
- A simple **memory test at 1 month predicts 6-month status far better** (score about 81) than any brain-map method.
- The sample is small. With about 50 patients, differences smaller than roughly 10 points cannot be detected. "No evidence" is not "proof of no effect".

### The one promising result (an idea to test, not a finding)

The curved-space AI got a score of 68 (alpha rhythm, 6-month question, using each region's position), which just cleared the correction. Our original flat model got 49 there. After the improved flat model, the same cell scored 59 to 75 depending on the random start:

![Random start changes the result](figures/plain/plain4_random_start.png)

Why we do **not** call this a finding:
- Our pre-planned run (random start 1) was not convincing (luck chance 10-15%). The better-looking runs came from looking at the data first.
- All three runs use the **same 52 patients**, so they are not independent confirmation. They show the AI's setup matters, not that the pattern would appear in new patients.
- It was one of **64** results we examined, so some high result is expected by luck (we expected about 3 "lucky" results among 64, and found 3).
- The same score moves by 14 points just from the random start, as large as the uncertainty from having few patients.

## What we can and cannot say

**We can say**
- Curved (hyperbolic) space showed **no advantage** over flat space for link guessing in these brain networks; flat was slightly better.
- A simple group average predicts links better than any AI map, and an AI that starts from it only matches it.
- Brain-map patterns **did not reliably predict** cognitive impairment, in either geometry, with this much data.

**We cannot say**
- "Curved space is worse for brain networks." We only showed no advantage on this task and these data.
- "Brain maps predict impairment" or "flat-space maps cannot predict it": the sample is too small to tell.
- That the promising alpha / 6-month result is real: it needs new patients.

## Limits to keep in mind
- Small sample: 151 stroke recordings from 79 patients (plus 106 recordings from a mild-impairment group used only to give the AI more to learn from); only 52-71 patients for the impairment question.
- Only one level of network density (the 200 strongest links) and two brain rhythms.
- Our flat model was barely tuned and the curved models were; the curved models could close the gap further if tuned the same way.
- We compared against the curved-space model's published numbers, retrained locally; the impairment comparison is one run each, not a paired test.

## What we would do next
1. Re-test the promising alpha / 6-month cell on **new patients** (or at least ask whether the data permit a hold-out cohort).
2. Run the same random-start repeats on the curved-space models, so both sides are judged with the same noise.
3. Tune both geometries equally before drawing a final conclusion about which space suits brain networks.

---
*All numbers are group-level; no patient data are in this document. Figures are produced by `scripts/plot_plain.py`; the original technical figures (`figures/fig1-fig5`) remain for experts.*
