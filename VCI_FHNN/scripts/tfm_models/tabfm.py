"""Adapter for scripts/aim2_tfm.py: Google TabFM 1.0 (Google Research), PyTorch build, regression checkpoint.

Package : tabfm 1.0.1, the PyPI wheel (code: github.com/google-research/tabfm, Apache-2.0). The GitHub main branch
          (commit dc64ff2, 2026-11-20) also says 1.0.1 but is newer than the wheel (it adds a K/V context cache).
          The run uses the wheel.
Weights : Hugging Face google/tabfm-1.0.0-pytorch, subfolder regression/, pinned revision REVISION below
          (TabFM Non-Commercial License v1.0; academic coursework = non-commercial use). Not gated.
The weights are read from the local Hugging Face cache only (no network at run time, no BigQuery, no cloud API).
Settings : TabFMRegressor defaults (norm_methods none + power, random feature shuffles, no feature crosses / SVD
           features / NNLS, max 500 features) and the default bfloat16 compute dtype of tabfm_v1_0_0_pytorch.load(),
           with three changes:
  - n_estimators = 2 (default 32). Reason: the GPU is shared by 6 full runs. Under that load one ensemble member
    costs about 1.4 s per fold, so 32 members x 5 folds x 5 feature sets x 200 shuffles would take days. 2 members
    (one with no normalisation, one with the power transform) keep one task at about 5 hours with --jobs 1.
  - batch_size = n_estimators (default 1): all members go through the model in one forward pass. This changes only
    the batching. Predictions differ from batch_size 1 by about 4e-3 SD (bfloat16 rounding).
  - random_state = the seed of the harness (0) instead of the library default 42.
float16 is not an option: it gives NaN predictions. float32 needs 6.6 GB of GPU memory.
The model (1.65 B parameters, 3.3 GB in bfloat16) is loaded once per process (module-level cache), because
aim2_tfm.py calls make_regressor once per fold and per permutation. In the main process the model goes back to the
CPU after each predict(), so that the idle main process does not hold GPU memory while the permutation workers run.
"""

from __future__ import annotations

import multiprocessing
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # read the pinned snapshot from the cache; never download here

import numpy as np
import torch

REPO_ID = "google/tabfm-1.0.0-pytorch"
REVISION = "77cb9cc1b4fd3a9c77fbb9552c218200bb4dab83"
N_ESTIMATORS = int(os.environ.get("TABFM_N_ESTIMATORS", "2"))   # library default is 32 (see the docstring)

INFO = {
    "package": "tabfm",
    "version": None,                                   # filled in below from tabfm.__version__
    "code": "PyPI wheel tabfm 1.0.1 (github.com/google-research/tabfm, Apache-2.0; GitHub main dc64ff2 is newer)",
    "checkpoint": f"{REPO_ID} (subfolder regression, revision {REVISION})",
    "license": "weights: TabFM Non-Commercial License v1.0 (non-commercial use only); code: Apache-2.0",
    "estimator": "tabfm.TabFMRegressor",
    "n_estimators": N_ESTIMATORS,
    "n_estimators_reason": "default 32 lowered for runtime: shared GPU (6 concurrent runs), target about 5 h per "
                           "task with --jobs 1 and 200 shuffles",
    "batch_size": N_ESTIMATORS,
    "dtype": "bfloat16 (default of tabfm_v1_0_0_pytorch.load); float16 gives NaN",
    "random_state": "seed of the harness (0); library default is 42",
    "non_default": "n_estimators, batch_size = n_estimators, random_state = 0; the main process moves the model "
                   "to the CPU after each predict()",
    "inference": "local only (no BigQuery / cloud API)",
}

try:
    import tabfm as _tabfm
    INFO["version"] = getattr(_tabfm, "__version__", None)
except Exception:                                      # noqa: BLE001  (INFO must import even without tabfm)
    _tabfm = None

_CACHE: dict = {}
_MAIN = multiprocessing.current_process().name == "MainProcess"


def _model(device: str):
    """The regression model on `device`, loaded once per process."""
    if "model" not in _CACHE:
        from huggingface_hub import snapshot_download
        from tabfm import tabfm_v1_0_0_pytorch
        path = snapshot_download(REPO_ID, revision=REVISION, allow_patterns=["regression/**"],
                                 local_files_only=True)
        _CACHE["model"] = tabfm_v1_0_0_pytorch.load(model_type="regression", checkpoint_path=path,
                                                    device=None, use_cache=False)   # bf16 on the CPU
    m = _CACHE["model"]
    if next(m.parameters()).device.type != torch.device(device).type:
        m.to(device)
    return m


class _TabFMReg:
    def __init__(self, seed: int, device: str):
        self.seed, self.device = seed, device

    def fit(self, X, y):
        self.X_, self.y_ = np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32).ravel()
        return self

    def predict(self, X):
        from tabfm import TabFMRegressor
        model = _model(self.device)
        try:
            reg = TabFMRegressor(model=model, n_estimators=N_ESTIMATORS, batch_size=N_ESTIMATORS,
                                 random_state=self.seed)
            reg.fit(self.X_, self.y_)
            return np.asarray(reg.predict(np.asarray(X, dtype=np.float32)), dtype=np.float32)
        finally:
            if _MAIN and self.device.startswith("cuda"):
                model.to("cpu")
                torch.cuda.empty_cache()


def make_regressor(seed: int, device: str):
    return _TabFMReg(seed, device)
