"""TabPFN adapter for scripts/aim2_tfm.py: the local TabPFNRegressor with the TabPFN v2 regression checkpoint.

Local inference only (package `tabpfn`). No `tabpfn-client` and no Prior Labs cloud API: the data stays on this machine.
The newer default checkpoints (v2.5 / v2.6 / v3 / v3.5) are gated on Hugging Face and need a token and a license
acceptance, so this adapter selects the ungated v2 regressor (Prior-Labs/TabPFN-v2-reg) explicitly.

Weights are loaded once per process: tabpfn caches the raw checkpoint (functools.lru_cache), and
TABPFN_MODEL_CACHE_SIZE=1 (set below, before the import) also caches the built model, so the
make_regressor() calls for each fold and each permutation do not rebuild it.
"""

from __future__ import annotations

import os

os.environ.setdefault("TABPFN_MODEL_CACHE_SIZE", "1")

from importlib.metadata import version as _pkg_version   # noqa: E402

from tabpfn import TabPFNRegressor                          # noqa: E402
from tabpfn.constants import ModelVersion                   # noqa: E402

N_ESTIMATORS = "auto"     # library default for v2 (create_default_for_version)

INFO = {
    "package": "tabpfn",
    "version": _pkg_version("tabpfn"),
    "class": "tabpfn.TabPFNRegressor (local inference)",
    "checkpoint": "Prior-Labs/TabPFN-v2-reg (tabpfn-v2-regressor.ckpt, HF revision 02a4470, not gated)",
    "model_version": "v2 (TabPFNRegressor.create_default_for_version(ModelVersion.V2))",
    "license": "weights: Prior Labs License 1.1 (priorlabs-1-1, Apache 2.0 with an attribution requirement); "
               "package: Apache-2.0",
    "n_estimators": "auto (library default; resolves to 8 for these feature sets)",
    "non_default": "model version v2 instead of the gated package default; random_state=seed; device from harness; "
                   "TABPFN_MODEL_CACHE_SIZE=1 (built-model cache, no effect on predictions)",
    "cloud_api": False,
}


def make_regressor(seed: int, device: str):
    """A new TabPFNRegressor (v2 regression checkpoint, library defaults) with a fixed seed and device."""
    return TabPFNRegressor.create_default_for_version(
        ModelVersion.V2, n_estimators=N_ESTIMATORS, random_state=seed, device=device)
