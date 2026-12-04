"""Mitra regressor (Amazon / AutoGluon) adapter for scripts/aim2_tfm.py, pure in-context mode.

Checkpoint: Hugging Face autogluon/mitra-regressor (v1, Apache-2.0), loaded with the Tab2D class of
autogluon.tabular (autogluon.tabular[mitra]==1.5.0, the newest release that accepts torch 2.6.0+cu124).

What it does (the same steps as autogluon.tabular.models.mitra.sklearn_interface.MitraRegressor with fine_tune=False,
n_estimators=1, but without its random 80/20 split):
  fit      fits the Mitra Preprocessor on ALL training rows (min-max scale of y, random sign flip of y and of each
           feature = library defaults random_mirror_regression / random_mirror_x). No gradient step.
  predict  one forward pass with all training rows as the support (context) set (TrainerFinetune.predict).
Why not MitraRegressor itself: with X_val=None its fit() fits the preprocessor on a random 80% subset drawn from the
unseeded global numpy RNG, so the y scale depends on an unseeded split. Here the preprocessor sees all rows and the
global numpy RNG is seeded with `seed` before the random sign flips, so a run is reproducible.
Why not TabularPredictor: it adds a holdout split / bagging around the model.
The weights are loaded once per process and device (module-level cache). They are never changed (no fine-tuning).
"""

from __future__ import annotations

import numpy as np

CHECKPOINT = "autogluon/mitra-regressor"
N_ESTIMATORS = 1          # library default (MitraModel and MitraRegressor)

INFO = {
    "package": "autogluon.tabular[mitra]",
    "version": None,                       # filled at import
    "checkpoint": CHECKPOINT,
    "checkpoint_revision": None,           # filled when the weights are loaded
    "license": "Apache-2.0",
    "n_estimators": N_ESTIMATORS,
    "fine_tune": False,
    "mode": "in-context only: Tab2D.from_pretrained + Preprocessor fitted on all training rows + "
            "TrainerFinetune.predict with all training rows as support; no fine-tuning, no bagging, "
            "no holdout split, no time limit",
    "settings": "library defaults otherwise: random_mirror_regression=True, random_mirror_x=True, "
                "use_quantile_transformer=False, shuffle_features=False, use_random_transforms=False, "
                "precision bfloat16 autocast, max_samples_support 8192, max_samples_query 1024",
    "non_default": "fine_tune=False (library default True); preprocessor fitted on all training rows instead of a "
                   "random 80% split; np.random seeded with seed before each fit",
}

try:
    import autogluon.tabular as _agt
    INFO["version"] = _agt.__version__
except Exception:                                          # noqa: BLE001
    pass

_MODELS: dict = {}


def _model(device: str):
    """Tab2D with the pretrained weights, loaded once per process and device."""
    if device not in _MODELS:
        from autogluon.tabular.models.mitra._internal.models.tab2d import Tab2D
        m = Tab2D.from_pretrained(CHECKPOINT, device=device)
        m = m.to(device)                                  # as TrainerFinetune.__init__ does
        m.eval()
        _MODELS[device] = m
        try:
            from huggingface_hub import hf_hub_download
            from pathlib import Path
            p = Path(hf_hub_download(repo_id=CHECKPOINT, filename="model.safetensors"))
            INFO["checkpoint_revision"] = p.parent.name     # snapshots/<commit hash>/model.safetensors
        except Exception:                                  # noqa: BLE001
            pass
    return _MODELS[device]


class MitraICL:
    """fit(X, y) / predict(X) with float32 numpy arrays."""

    def __init__(self, seed: int = 0, device: str = "cuda", n_estimators: int = N_ESTIMATORS):
        self.seed, self.device, self.n_estimators = seed, device, n_estimators

    def fit(self, X, y):
        from autogluon.tabular.models.mitra._internal.core.trainer_finetune import TrainerFinetune
        from autogluon.tabular.models.mitra._internal.data.preprocessor import Preprocessor
        from autogluon.tabular.models.mitra.sklearn_interface import MitraRegressor

        self.X = np.array(X, dtype=np.float32, copy=True)
        self.y = np.array(y, dtype=np.float32, copy=True).ravel()
        base = MitraRegressor(device=self.device, fine_tune=False, n_estimators=self.n_estimators,
                              seed=self.seed, verbose=False)
        cfg, _ = base._create_config("regression", 1)
        cfg.task = "regression"
        hp = cfg.hyperparams
        model = _model(self.device)
        np.random.seed(self.seed)                   # the random sign flips of the Preprocessor use np.random
        rng = np.random.RandomState(cfg.seed)
        self.trainers = []
        for _ in range(self.n_estimators):
            t = TrainerFinetune.__new__(TrainerFinetune)          # only the parts that predict() needs
            t.cfg, t.model, t.device, t.rng, t.n_classes, t.verbose = cfg, model, self.device, rng, 0, False
            t.preprocessor = Preprocessor(
                dim_embedding=hp["dim_embedding"], n_classes=0, dim_output=hp["dim_output"],
                use_quantile_transformer=hp["use_quantile_transformer"],
                use_feature_count_scaling=hp["use_feature_count_scaling"],
                use_random_transforms=hp["use_random_transforms"], shuffle_classes=hp["shuffle_classes"],
                shuffle_features=hp["shuffle_features"], random_mirror_x=hp["random_mirror_x"],
                random_mirror_regression=hp["random_mirror_regression"], task=cfg.task)
            t.preprocessor.fit(self.X.copy(), self.y.copy())
            self.trainers.append(t)
        return self

    def predict(self, X):
        Xq = np.asarray(X, dtype=np.float32)
        preds = [t.predict(self.X.copy(), self.y.copy(), Xq.copy()) for t in self.trainers]
        return (sum(preds) / len(preds)).astype(np.float32).ravel()


def make_regressor(seed: int, device: str):
    return MitraICL(seed=seed, device=device)
