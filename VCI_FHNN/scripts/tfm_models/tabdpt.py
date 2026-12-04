"""TabDPT (Layer 6) adapter for scripts/aim2_tfm.py. Exploratory, post hoc (user request 2026-11-29).

TabDPT is a tabular foundation model: a transformer pretrained on real tables that predicts by in-context learning.
fit() stores the (standardised) training rows. predict() runs the network with those rows as context.
Package: pip install tabdpt==1.3.2 (github.com/layer6ai-labs/TabDPT). The weights tabdpt1_3.safetensors download
automatically from the official Hugging Face repository Layer6/TabDPT (Apache-2.0, not gated).

Settings are the library defaults, with three exceptions:
  use_flash=False  the default FlashAttention SDPA backend has no kernel for this GPU (Turing, sm 7.5):
                   "No available kernel". The model then runs in float32 with the default SDPA backend.
  compile=False    torch.compile needs Triton, which is not available on Windows.
  verbose=False    no tqdm bar for each predict call.
predict uses the default n_ensembles=8 and context_size=None (all training rows, at most 57 here, so the default
context reduction "subsample" has no effect), with seed=<seed> for the feature permutations of the ensemble.

The network is loaded once per process (module-level cache) and shared by all regressors, through the
_load_model hook that the library documents for this purpose. The network is used in eval and inference mode only,
so sharing it does not change the predictions.
"""

from __future__ import annotations

import numpy as np

N_ENSEMBLES = 8          # library default of TabDPTRegressor.predict
CHECKPOINT = "Layer6/TabDPT/tabdpt1_3.safetensors"

try:
    from importlib.metadata import version as _v
    _VERSION = _v("tabdpt")
except Exception:                                    # package not installed in this env
    _VERSION = None

INFO = {
    "package": "tabdpt",
    "version": _VERSION,
    "source": "https://github.com/layer6ai-labs/TabDPT",
    "checkpoint": CHECKPOINT,
    "hf_revision_note": "downloaded by tabdpt.TabDPTEstimator.download_weights (hf_hub_download, latest revision)",
    "license": "Apache-2.0 (code and weights; HF model card license: apache-2.0, not gated)",
    "n_ensembles": N_ENSEMBLES,
    "context_size": "None (all training rows; <= 57 rows, model max features 128)",
    "context_reduction": "subsample (default; inactive because context_size=None)",
    "normalizer": "standard (default)",
    "non_default": {"use_flash": False, "compile": False, "verbose": False},
    "non_default_reason": "FlashAttention SDPA kernel unavailable on Turing sm 7.5; torch.compile needs Triton "
                          "(not on Windows); verbose off only hides tqdm",
    "seed": "predict(seed=0); harness seed",
}

_CACHE: dict = {}
_CLS = None


def _regressor_class():
    """TabDPTRegressor subclass that reuses one loaded network per (device, use_flash, clip_sigma)."""
    global _CLS
    if _CLS is None:
        from tabdpt import TabDPTRegressor

        class _CachedTabDPTRegressor(TabDPTRegressor):
            def _load_model(self) -> None:
                key = (self.device, self.use_flash, self.clip_sigma, self.model_weight_path)
                if key not in _CACHE:
                    super()._load_model()
                    _CACHE[key] = (self.model, self.path)
                self.model, self.path = _CACHE[key]

        _CLS = _CachedTabDPTRegressor
    return _CLS


class _TabDPTAdapter:
    def __init__(self, seed: int, device: str):
        self.seed = int(seed)
        self.est = _regressor_class()(device=device, use_flash=False, compile=False, verbose=False)

    def fit(self, X, y):
        self.est.fit(np.ascontiguousarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32).ravel())
        return self

    def predict(self, X):
        p = self.est.predict(np.ascontiguousarray(X, dtype=np.float32), n_ensembles=N_ENSEMBLES, seed=self.seed)
        return np.asarray(p, dtype=np.float32).ravel()


def make_regressor(seed: int, device: str):
    return _TabDPTAdapter(seed, device)
