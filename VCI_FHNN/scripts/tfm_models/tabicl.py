"""TabICL v2 regressor (soda-inria/tabicl, BSD-3-Clause) for scripts/aim2_tfm.py. Exploratory, post hoc.

Library defaults (n_estimators 8, norm_methods ["none", "power"], latin feature shuffles, outlier threshold 4.0,
use_amp "auto") with random_state = seed and the given device. The official v2 regression checkpoint
'tabicl-regressor-v2-20260212.ckpt' comes from the Hugging Face repo jingang/TabICL (the package default).
The checkpoint is loaded once per process: _load_model of TabICLRegressor is replaced by a version that reuses a
module-level model (the weights are read-only in eval mode, so the reuse does not change the predictions).
"""

from __future__ import annotations

from importlib.metadata import version

from tabicl import TabICLRegressor

CHECKPOINT = "tabicl-regressor-v2-20260212.ckpt"
N_ESTIMATORS = 8                                    # library default

INFO = {
    "package": "tabicl",
    "version": version("tabicl"),
    "model": "TabICL v2 regressor (TabICLRegressor)",
    "checkpoint": f"hf://jingang/TabICL/{CHECKPOINT}",
    "license": "BSD-3-Clause (code and checkpoint, soda-inria/tabicl)",
    "n_estimators": N_ESTIMATORS,
    "settings": "library defaults; random_state=seed; device from --device; weights cached once per process",
}

_CACHE: dict = {}


class _CachedTabICLRegressor(TabICLRegressor):
    """TabICLRegressor that loads the checkpoint once per process and device."""

    def _load_model(self) -> None:
        key = (self.checkpoint_version, str(self.device_))
        if key not in _CACHE:
            super()._load_model()
            self.model_.to(self.device_)
            _CACHE[key] = (self.model_, self.model_config_, self.model_path_)
        self.model_, self.model_config_, self.model_path_ = _CACHE[key]


def make_regressor(seed: int, device: str):
    return _CachedTabICLRegressor(n_estimators=N_ESTIMATORS, checkpoint_version=CHECKPOINT,
                                  device=device, random_state=seed)
