# VCI_FHNN: FHNN arm of the VCI MEG project

This folder is the complete working folder of the fully hyperbolic neural network (FHNN) arm of the
ELEC/COMP 576 final project. It holds the code, the frozen study configuration, the data (local only),
the original FHNN repository, the results, the figures, and the project wiki.

- **Aim 1:** link prediction on MEG phase-locking value (PLV) brain graphs (alpha band primary, theta band alternative).
- **Aim 2:** classification of cognitive impairment (MoCA) from the FHNN embeddings.

## One-click run

| System | Command |
|---|---|
| Windows | Double-click `run_all.bat` (or run `run_all.bat` in a terminal) |
| Linux, macOS, Git Bash | `./run_all.sh` |
| Conda env already active | `python run_all.py` |

The launchers create the conda environment `vci-fhnn` from `environment.yml` when it is missing.
Then they run `run_all.py`, which does every step of both aims for the alpha and theta bands.

- The runner skips each step whose output already exists. If a step stops, run the runner again to continue.
- Each step writes its console output to `logs/run_all/<step>.log`.
- The two Aim 1 sweeps (195 training runs each) take most of the time: many hours on a CPU.

Useful options (they also work with `run_all.bat` and `run_all.sh`):

```text
python run_all.py --list               show each step and its status; runs nothing
python run_all.py --dry-run            show the commands of the steps still to do
python run_all.py --only aim2          run only the steps whose name contains "aim2"
python run_all.py --from aim1_eval     start at a step
python run_all.py --force --only aim1_eval_theta   run a step again
python run_all.py --bands Alpha        one band only
```

The freeze steps write the sweep winner into `config/study_config.yaml`. The runner freezes only when the
config has no winner for that band. It does not replace a winner unless you give `--force`.

## Layout

```text
VCI_FHNN/
├── run_all.py / .bat / .sh  one-click pipeline
├── environment.yml          conda env vci-fhnn (Python 3.10, PyTorch 2.5.1 CPU, geoopt 0.5.0, scikit-learn 1.7.0)
├── config/study_config.yaml every frozen choice (band, threshold, seeds, folds, sweep, frozen winners)
├── src/                     shared helpers: fhnn_data.py (config, Step 0 arrays, fold graphs, edge split), subnetworks.py
├── scripts/                 one script for each step (run_all.py calls them in order)
├── notebooks/               exploration only
├── data/                    LOCAL ONLY (git-ignored)
│   ├── PLV mats/            raw PLV matrices {VCI,MCI}/<site>/ and the de-identified REDCap export
│   ├── interim/             Step 0 outputs: plv_<band>.npy, adj_top5_<band>.npy, manifest.csv, splits.csv
│   └── labels/              labels.csv (MoCA at 1, 6, 12, 24 months)
├── fhnn_vci_public/         original FHNN repository (Pantazis group). Never modified. Git-ignored.
├── logs/                    training runs and runner logs (git-ignored)
├── runs/                    Run 0 working copies of the original repository (git-ignored)
├── results/                 run0_original/, aim1/ (sweep, Stage A, test scores), aim2/ (models, tuning); theta/ sub-folders
├── figures/                 learning curves and test metrics; figures/theta/
└── deep_learning_wiki/      the Obsidian wiki of the project (methods, code, results)
    ├── wiki/                the pages: final-project/, implementation/, results/, concepts/, sources/
    ├── deliverables/        proposal and other outputs
    └── raw/                 source files (lecture slides, papers, drafts). Git-ignored.
```

## Steps

`run_all.py --list` shows the full list. In order:

1. `run0_original_reference.py`: runs the unchanged original pipeline on a copy (reference only).
2. `step0_build_dataset.py`: MAT files to graphs and the manifest. Then `make_labels.py` reads the REDCap
   export and writes `data/labels/labels.csv`. Then Step 0 runs again, so the folds are stratified by MoCA class.
3. For each band (alpha, then theta):
   1. `aim1_reference_auc.py`: group-template, common-neighbour, and Adamic-Adar reference AUCs.
   2. `run_sweep.py run`, then `run_sweep.py freeze`: Aim 1 hyperparameter sweep (uses `aim1_train_fold.py`).
   3. `aim1_stageA_run.py`, `aim1_stageA_compare.py`, `aim1_stageA_train_val.py`: retrain the winner and the baseline with test scoring.
   4. `aim1_eval.py`, `aim1_threshold_metrics.py`: Aim 1 test scores with bootstrap CIs.
   5. `aim2_embed.py`, `aim2_classify.py`, `aim2_threshold_metrics.py`, `aim2_tune.py`: Aim 2 models M1 to M4,
      for the tasks `current` (1-month MoCA class) and `moca6m` (6-month MoCA), also with subnetwork features only.
   6. Plots, then `aim2_wiki_build.py`: rebuilds the Aim 2 result pages in `deep_learning_wiki/wiki/results/`.

## Wiki

Open `deep_learning_wiki/` as an Obsidian vault, or read the Markdown files directly. Start with:

| Page | Content |
|---|---|
| `wiki/final-project/final-project.md` | Project hub |
| `wiki/final-project/final-project-simplified-report.md` | Short plain-language report of the FHNN arm |
| `wiki/final-project/final-project-implementation-plan.md` | What to run and why (code audit, steps, sweep) |
| `wiki/implementation/impl-overview.md` | Code documentation: one page for each script |
| `wiki/results/results-overview.md` | Results by aim and band, with the headline numbers |

## Set up on a new computer

1. Clone the repository.
2. Put the `PLV mats` folder in `VCI_FHNN/data/` (ask the data owner).
3. Run `run_all.bat` or `run_all.sh`. It creates the conda env and clones `fhnn_vci_public` when they are missing.
   The original repository keeps its `.npy` files in Git LFS. If Run 0 fails, run `git lfs pull` in `fhnn_vci_public/`.

## Data rules

- Git ignores `data/`, `logs/`, `runs/`, `fhnn_vci_public/`, and `deep_learning_wiki/raw/`.
- Git ignores files with one row for each subject, recording, or edge pair (predictions, per-pair and per-graph scores).
- Git ignores large result files (tuning grids, permutation nulls). `run_all.py` makes them again.
- Git ignores console logs (`results/**/*stdout*.txt`), sweep smoke tests (`results/aim1/sweep_smoke*/`),
  and the personal assistant file `deep_learning_wiki/CLAUDE.md`.
- Figures and summaries show group-level results only: no subject IDs and no single-subject plots.
