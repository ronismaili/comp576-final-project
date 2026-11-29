# Review: vci_meg_proposal_4page_final.tex

Reviewed 2026-11-18. File: `C:\Users\yvakilna\Dropbox\Apps\Overleaf\deep_learning_proposal\vci_meg_proposal_4page_final.tex`

Line numbers refer to the file as it was on that date. Tick each box once it's handled, and write your reply after **Response:** under each comment (for example: accepted, changed differently, or rejected and why).

---

## 1. Pretraining loss does not match the code (lines 129–133)

Checked against `fhnn_vci_public/models/base_models.py` and `utils/eval_utils.py`. The training script turns the margin loss on (`args.use_margin_loss = True` in `step2_train_graph_iteration.py`).

### Comment 1.1: The margin is applied to probabilities, not squared distances

- [ ] The decoder converts the squared distance into a Fermi–Dirac probability, and the loss compares those probabilities. The sentence "to report probabilities, the distance is passed through a Fermi–Dirac function" is wrong: the probabilities are used for training, not just reporting.

> **Response:** Yes, that's correct

### Comment 1.2: One sampled non-edge per true edge, averaged

- [ ] Each true edge is paired with one sampled non-edge, and the loss is averaged. It is not a double sum over all true-edge and non-edge pairs.

> **Response:** yes

### Comment 1.3: Replacement text for the subsection

- [ ] Proposed replacement LaTeX, which fixes 1.1 and 1.2. Confirmed correct: the Euclidean model uses (normalized) Euclidean squared distance, not an inner product.

```latex
\subsection{Pretraining objective}
The pretraining task asks whether the embeddings can tell which pairs of regions are connected. The decoder turns the squared distance $d_{ij}^2$ between the embeddings of regions $i$ and $j$ (geodesic for the hyperbolic models, Euclidean for the GCN autoencoder) into an edge probability $p_{ij}$ with a sigmoid-shaped Fermi--Dirac function \citep{chami_hgcn_2019}, so closer regions receive higher probabilities. Each true edge $(i,j)$ is paired with one randomly sampled non-edge $(u,v)$, and we minimize the margin loss
\begin{equation}
\mathcal{L}=\frac{1}{|\mathcal{E}^+|}\sum_{k=1}^{|\mathcal{E}^+|}\max\big(0,\;m-p_{i_kj_k}+p_{u_kv_k}\big),
\end{equation}
which pushes each true edge's probability above that of its paired non-edge by a margin $m$, the same idea as the triplet loss used to train face embeddings. node2vec keeps its own random-walk objective. We train with Riemannian Adam, a version of Adam that keeps the hyperbolic parameters on the curved space, starting from published hyperparameters \citep{ramirez_fully_2025}, with gradient clipping and early stopping on validation edges.
```

> **Response:** yes

### Comment 1.4: Margin value (note for the team, not the proposal)

- [ ] The default margin is `margin = 2.0`. A difference between two probabilities can't be larger than 1, so this hinge never switches off. In practice the loss just maximizes p(true edge) − p(non-edge).

> **Response:** fix it

---

## 2. Contradictions between sections

### Comment 2.1: Unseen patients (lines 136 and 115)

- [ ] Line 136 says "trained on graphs from all subjects", but the next sentence says test patients are unseen. The Fig. 1 caption also says "using all recordings". Change both to "graphs from the training patients".

> **Response:** yes

### Comment 2.2: Not all patients had a stroke (line 59 vs line 84)

- [ ] The Introduction says "the patients in our dataset underwent minor strokes", but the Dataset section includes patients with mild cognitive impairment. Say "our stroke patients" or "most patients".

> **Response:** All a subset of the subjects underwent stroke, change all patients to subjects

### Comment 2.3: Not all patients are impaired (line 59)

- [ ] "They exhibited symptoms of cognitive impairment" says every patient is impaired, but Aim 2 depends on some being cognitively normal (MoCA ≥ 26). Suggested: "Minor stroke can still cause slowed thinking, inattention and poor planning…"

> **Response:** not all patients are impaired, even after stroke. but they do show certain signs.

### Comment 2.4: Unsupported claim in the abstract (line 52)

- [ ] "In our cohort the overall strength of this coordination does not track cognition" lost its evidence when the preliminary-results paragraph was cut. Either restore one sentence in the Introduction, or soften it to "we ask whether the arrangement of this coordination reflects cognition."

> **Response:** use this: we ask whether the arrangement of this coordination reflects cognition

### Comment 2.5: Aim 1 hypothesis has no matching experiment (line 75 vs line 136)

- [ ] Aim 1 predicts that hyperbolic encoders win "at low dimension", but Experiments no longer varies the dimension. Add: "We repeat this for embedding dimensions $d\in\{2,3,8,16\}$."

> **Response:** remove low dimension

### Comment 2.6: Baselines and statistics missing from Experiments (lines 76 and 205 vs line 138)

- [ ] Aim 2 promises raw-connectivity, node-degree and majority-class baselines. Risks promises permutation p-values and site-stratified cross-validation. The Aim 2 Experiments paragraph has none of these. Add: "The same classifiers are trained on raw PLV edges, node degree and a majority-class rule, and significance is assessed with permutation tests."

> **Response:** we are not using baseline, remove it from everywhere

### Comment 2.7: The table sentence overstates what we build on (line 141)

- [ ] "The public repository our implementation builds on" isn't true for two rows. The GCN autoencoder runs in the FHNN code base, not `tkipf/gae`, and node2vec comes from PyTorch Geometric. Use: "…the paper that introduced it, and its reference code repository."

> **Response:** 

### Comment 2.8: Aim vs. Task naming (lines 136–138 and 115 vs lines 170–197)

- [ ] Experiments and the Fig. 1 caption say "Aim 1/2", while the Timeline section and figure say "Task 1/2". Pick one.

> **Response:** change all task1/2 to aim1/2

### Comment 2.9: Misleading figure label (line 101)

- [ ] "One-hot encoded" sits under the PLV box, but one-hot describes the node features, not the graph. Suggested: `$90\times90$ PLV\\(AAL atlas)\\top 5\%, binary`

> **Response:** no keep this

### Comment 2.10: "Radius" undefined for Euclidean encoders (line 138)

- [ ] The note that the radius is the vector norm for Euclidean encoders was cut. Add back "(for Euclidean encoders, the vector norm)".

> **Response:** ok, add

### Comment 2.11: Validation split (line 136)

- [ ] The code uses 5% validation and 10% test edges, not 10% and 10%. Either state 5/10, or say we will change the split.

> **Response:** use 5/10

---

## 3. Grammar and typos

### Comment 3.1: Line 52, graph sentence

- [ ] Current: "are represented functional connectivity graph with 90 nodes"

- Suggested: "Each recording is represented as a functional connectivity graph with 90 nodes (brain regions)."

> **Response:** yes

### Comment 3.2: Line 52, MoCA sentence

- [ ] Current: "predict each patient's category on the MoCA scores, which track…"

- Suggested: "predict each patient's MoCA category, a clinical measure of cognitive impairment."

> **Response:** yes

### Comment 3.3: Line 52, last sentence of the abstract

- [ ] Current: "Each team member trains one encoder and use … MoCA scores ."

- It repeats the previous sentence, and the abstract never mentions the hyperbolic-vs-Euclidean comparison in the title.
- Suggested: "Each team member trains one encoder, comparing hyperbolic and Euclidean embedding spaces."

> **Response:** yes

### Comment 3.4: Line 59, MEG sentence

- [ ] Current: "the logical step was to use non-invasive brain recording using MEG"

- Suggested: "we therefore measure brain function directly with magnetoencephalography (MEG) and characterize it through functional connectivity."

> **Response:** yes

### Comment 3.5: Line 68, typo

- [ ] Current: "to out current knowledge"

- Suggested: "to our knowledge"

> **Response:** yes

### Comment 3.6: Line 88, atlas sentence

- [ ] Current: "source-imaged into the 90 AAL brain atlas"

- Suggested: "source-imaged and parcellated into the 90 regions of the AAL atlas"

> **Response:** yes

### Comment 3.7: Line 115, caption grammar

- [ ] Current: "recordings is used"

- Suggested: "recordings are used"

> **Response:** yes

### Comment 3.8: Line 138, classifier sentence

- [ ] Current: "train Random forests … classify each graph in their … class"

- Suggested: "train random forests … classify each patient into an impairment class"

> **Response:** yes

### Comment 3.9: Line 138, metrics list

- [ ] Current: "balanced accuracy (mean recall over classes), macro-F1."

- Suggested: "…and macro-F1."

> **Response:** yes

---

## 4. Question for the team

### Comment 4.1: "Ours" in Table I

- [ ] Table I labels `dimitriospantazis/fhnn_vci_public` as "FHNN code base (ours)". It is the Pantazis group's repository, so keep "ours" only if the team counts it as its own.

> **Response:** remove ours

---

## 5. Checked and correct

- **Equations:** the PLV formula, the Lorentz model and the geodesic-distance formula are all correct.
- **Training settings, checked against the code:** the Fermi–Dirac decoder, Riemannian Adam, gradient clipping (0.1) and early stopping all match.
- **Euclidean distance:** the Euclidean model scores edges by distance, not an inner product.
- **Claims attributed to papers:** what the text says about Marsh et al. 2020, Baker et al. 2024 and Ramirez et al. 2025 matches the papers.
- **Citations:** all 20 resolve and their metadata matches (see the citation check in the earlier session).
- **AI declaration:** accurate.

> **Response:** good
