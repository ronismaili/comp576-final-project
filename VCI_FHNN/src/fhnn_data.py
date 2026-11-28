"""Shared data helpers for the corrected FHNN pipeline (Aim 1 training, sweep, evaluation).

Everything here is deterministic: the same config gives the same graphs, folds and edge splits,
so aim1_train_fold.py, run_sweep.py and aim1_eval.py all score identical pairs.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]            # .../VCI_FHNN
FHNN = ROOT / "fhnn_vci_public"
CONFIG = ROOT / "config" / "study_config.yaml"
INTERIM = ROOT / "data" / "interim"
BAND_NAMES = {0: "Delta", 1: "Theta", 2: "Alpha", 3: "Beta", 4: "Gamma"}


def add_fhnn_to_path() -> None:
    """Make the original FHNN package importable without copying it."""
    p = str(FHNN)
    if p not in sys.path:
        sys.path.insert(0, p)


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def band_tag(cfg: dict, band: str | None = None) -> str:
    return (band or BAND_NAMES[cfg["data"]["band_index"]]).lower()


def band_subdir(cfg: dict, band: str | None = None) -> str:
    """'' for the primary band (outputs stay where they were); otherwise the band tag (e.g. 'theta')."""
    tag = band_tag(cfg, band)
    return "" if tag == band_tag(cfg) else tag


def band_path(base: Path, cfg: dict, band: str | None = None) -> Path:
    """base for the primary band; base/<tag> for an alternative band."""
    sub = band_subdir(cfg, band)
    return base / sub if sub else base


def tuned_block(cfg: dict, band: str | None = None) -> dict:
    """The frozen sweep winner for this band: fhnn_tuned (primary) or fhnn_tuned_<tag> (alternative)."""
    sub = band_subdir(cfg, band)
    return cfg.get(f"fhnn_tuned_{sub}" if sub else "fhnn_tuned") or {}


# ----------------------------------------------------------------------------- graphs and folds
@dataclass
class FoldGraphs:
    train: list[int]      # manifest rows used for training
    val: list[int]        # rows of the early-stopping validation subjects
    test: list[int]       # rows of the fold-k test subjects (all visits)


def load_dataset(cfg: dict, band: str | None = None):
    """Return (adjacency array R x 90 x 90 uint8, manifest DataFrame, splits DataFrame)."""
    tag = band_tag(cfg, band)
    adj = np.load(INTERIM / f"adj_top5_{tag}.npy")
    man = pd.read_csv(INTERIM / "manifest.csv")
    spl = pd.read_csv(INTERIM / "splits.csv")
    if len(man) != adj.shape[0]:
        raise ValueError(f"manifest has {len(man)} rows but adj_top5_{tag}.npy has {adj.shape[0]}")
    return adj, man, spl


def fold_graphs(man: pd.DataFrame, spl: pd.DataFrame, k: int, cohorts: tuple[str, ...] = ("VCI", "MCI")) -> FoldGraphs:
    """Subject-level assignment: test = fold k; validation = val_for_fold_k subjects; train = the rest."""
    s = spl.set_index("subject_key")
    m = man[man.cohort.isin(cohorts)]
    fold = m.subject_key.map(s["fold"])
    vf = m.subject_key.map(s[f"val_for_fold_{k}"])
    if fold.isna().any() or vf.isna().any():
        raise ValueError(f"{int((fold.isna() | vf.isna()).sum())} manifest rows have no fold in splits.csv; "
                         "run step0_build_dataset.py again")
    is_val = vf.astype(bool)
    test = m.row[fold == k].tolist()
    val = m.row[(fold != k) & is_val].tolist()
    train = m.row[(fold != k) & ~is_val].tolist()
    keys = lambda rows: set(man.loc[man.row.isin(rows), "subject_key"])   # noqa: E731
    assert not (keys(train) & keys(val)) and not (keys(train) & keys(test)) and not (keys(val) & keys(test)), \
        "a subject appears in two of train / validation / test"
    return FoldGraphs(train, val, test)


# ----------------------------------------------------------------------------- edges
@dataclass
class EdgeSplit:
    train_pos: np.ndarray       # (n, 2) training edges (encoder input + training targets)
    val_pos: np.ndarray         # held-out validation edges
    val_neg: np.ndarray         # fixed non-edges, same count as val_pos
    test_pos: np.ndarray        # held-out test edges
    test_neg: np.ndarray        # fixed non-edges, same count as test_pos
    train_eval_neg: np.ndarray  # fixed non-edges, same count as train_pos (train curve only)
    neg_pool: np.ndarray        # non-edges that training may sample from (excludes val/test non-edges)


def split_edges(adj: np.ndarray, row: int, val_prop: float, test_prop: float, split_seed: int) -> EdgeSplit:
    """Deterministic per-graph edge split. The seed depends on the manifest row, not on list order."""
    rng = np.random.default_rng([split_seed, row])
    iu = np.triu_indices(adj.shape[0], 1)
    w = adj[iu]
    pos = np.stack([iu[0][w == 1], iu[1][w == 1]], 1)
    neg = np.stack([iu[0][w == 0], iu[1][w == 0]], 1)
    pos = pos[rng.permutation(len(pos))]
    neg = neg[rng.permutation(len(neg))]
    n_val, n_test = int(len(pos) * val_prop), int(len(pos) * test_prop)
    val_pos, test_pos, train_pos = pos[:n_val], pos[n_val:n_val + n_test], pos[n_val + n_test:]
    val_neg, test_neg = neg[:n_val], neg[n_val:n_val + n_test]
    pool = neg[n_val + n_test:]
    train_eval_neg = pool[:len(train_pos)]
    return EdgeSplit(train_pos, val_pos, val_neg, test_pos, test_neg, train_eval_neg, pool)


def build_graph(adj: np.ndarray, row: int, ecfg: dict, normalize_adj: bool = True, normalize_feats: bool = True) -> dict:
    """One graph ready for LPModel: encoder input uses only the training edges (held-out edges hidden)."""
    import scipy.sparse as sp
    import torch
    add_fhnn_to_path()
    from utils.data_utils import process                    # original FHNN preprocessing

    es = split_edges(adj[row], row, ecfg["val_prop"], ecfg["test_prop"], ecfg["split_seed"])
    n = adj.shape[1]
    tp = es.train_pos
    a_train = sp.csr_matrix((np.ones(len(tp)), (tp[:, 0], tp[:, 1])), shape=(n, n))
    a_train = a_train + a_train.T
    adj_norm, feats = process(a_train, np.eye(n), int(normalize_adj), int(normalize_feats))
    T = lambda x: torch.as_tensor(x, dtype=torch.long)     # noqa: E731
    return {"row": row, "adj_train_norm": adj_norm, "features": feats,
            "train_pos": T(es.train_pos), "neg_pool": T(es.neg_pool), "train_eval_neg": T(es.train_eval_neg),
            "val_pos": T(es.val_pos), "val_neg": T(es.val_neg),
            "test_pos": T(es.test_pos), "test_neg": T(es.test_neg)}
