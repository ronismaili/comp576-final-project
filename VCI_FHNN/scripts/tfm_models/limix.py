"""LimiX-16M adapter for scripts/aim2_tfm.py (exploratory, user request 2026-11-29).

LimiX is a tabular foundation model by Stable AI (Tsinghua origin). It predicts by in-context learning.
Code: official GitHub repo limix-ldm-ai/LimiX (cloned to C:/Users/yvakilna/tfm_src/limix, NOT pip-installed,
because its pyproject asks for Python >= 3.12 and torch >= 2.9.1; the code runs on Python 3.11 + torch 2.6).
Weights: Hugging Face stable-ai/LimiX-1_16M, file LimiX-1_16M.ckpt, pinned revision. This is the LimiX-16M model as the
current GitHub README links it. The original 2025 file (stable-ai/LimiX-16M = stableai-org/LimiX-16M) has an old config
that the current loader rejects (KeyError 'tf_mlp_layer_type'), so the re-released 16M checkpoint is used.
Config: the packaged regression config without retrieval (reg_default_noretrieval.json, 8 ensemble members).

Windows work-arounds (no change to the math):
  * triton is not available for torch 2.6 on Windows. The LimiX v1.0 code imports triton at module level only for its
    RMSNorm kernel. This adapter puts a stub module 'triton' in sys.modules and replaces TritonRMSNorm.forward with the
    same RMSNorm in plain PyTorch (fp32 compute, output cast to the input dtype, exactly what the kernel does).
  * flash-attn is not installed. LimiX then uses torch scaled_dot_product_attention (its own fallback path).
  * The predictor's disk-cache manager creates '/mnt/public/infe_cache' in __init__ (on the current drive). The cache is
    off (use_data_cache=False), so the adapter replaces that __init__ so that it creates no folder.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import sys
import types

import numpy as np

LIMIX_SRC = r"C:\Users\yvakilna\tfm_src\limix"
HF_REPO = "stable-ai/LimiX-1_16M"
HF_FILE = "LimiX-1_16M.ckpt"
HF_REVISION = "3a7c18ac7876fa0f4418cc077abc12630c4fefbf"
CODE_COMMIT = "2fb28fb727859f3f3e558e6632c068491e9097b8"
CONFIG_NAME = "reg_default_noretrieval.json"

INFO = {
    "package": "LimiX (ldm-limix 2.0.0 source, github.com/limix-ldm-ai/LimiX, v1_0 inference path)",
    "code_commit": CODE_COMMIT,
    "checkpoint": f"{HF_REPO}/{HF_FILE} @ {HF_REVISION}",
    "checkpoint_sha256": "0862b8aacc4669ead009ad418c83d33c143396b7aeec069e7d0d667aa70a168a",
    "license": "Stable AI Technology Co., Ltd. License v1.0 (Apache-2.0 derived, plus Section 10 attribution and "
               "model-naming terms; HF card license_name limix-1-16m-license-v1.0). Internal research use does not "
               "trigger Section 10.",
    "config": f"ldm_limix/config/{CONFIG_NAME} (no retrieval, 8 ensemble members)",
    "settings": "LimiXPredictor defaults: mix_precision=True, outlier_remove_std=12, softmax_temperature=0.9, "
                "regression_decoder_type set by the checkpoint, seed=0 (harness SEED), task_type='Regression'",
    "non_default": "triton stub + plain-PyTorch RMSNorm (same math as the triton kernel); torch SDPA attention "
                   "(no flash-attn); disk-cache folder creation disabled; Python 3.11 / torch 2.6.0+cu124 instead "
                   "of the recommended 3.12 / 2.9.1; checkpoint = 2026 re-release LimiX-1_16M (see docstring)",
    "target": "the harness passes a standardised y; LimiX v1_0 regression predicts on the y scale it is given",
    "speed": "ensemble size kept at the default 8. The Yeo-Johnson lambda search of the 4 power members (about 2/3 of "
             "the time) is memoised by exact column bytes; outputs are bit-identical (checked). Timing check (current_reg, 4 shuffles, 2 jobs, shared GPU): 124 s for the 5 feature sets, about 1 min per warm shuffle "
             "and worker, so about 1.5-2 h per task with 200 shuffles; no need to lower the ensemble size",
}


def _install_triton_stub() -> bool:
    """A stub 'triton' so that the LimiX v1_0 modules import. The stub kernels are never called (see _patch).

    The stub stays in sys.modules only while the LimiX modules import (torch.cuda init rejects a module without a spec).
    """
    if "triton" in sys.modules or importlib.util.find_spec("triton") is not None:
        return False

    def _deco(*a, **k):
        if len(a) == 1 and callable(a[0]) and not k:
            return a[0]
        return lambda f: f

    tr = types.ModuleType("triton")
    tl = types.ModuleType("triton.language")
    def _attr(value):
        def ga(name):
            if name.startswith("__"):
                raise AttributeError(name)
            return value
        return ga

    tl.__getattr__ = _attr(object())                            # tl.constexpr, tl.float32, ... (annotations only)
    tr.language = tl
    tr.jit = tr.autotune = tr.heuristics = _deco
    tr.Config = lambda *a, **k: None
    tr.next_power_of_2 = lambda n: 1 << (int(n) - 1).bit_length()
    tr.__getattr__ = _attr(_deco)
    sys.modules["triton"] = tr
    sys.modules["triton.language"] = tl
    return True


_STATE: dict = {}


def _patch():
    if _STATE:
        return _STATE
    if LIMIX_SRC not in sys.path:
        sys.path.insert(0, LIMIX_SRC)
    import torch
    stub = _install_triton_stub()
    try:
        import ldm_limix                                          # noqa: F401  (router)
        from ldm_limix.model.v1_0 import loading                  # noqa: F401  (model, layers, norms)
        from ldm_limix.model.v1_0.operators import triton_rmsnorm as trn
        from ldm_limix.inference.v1_0 import predictor as v1p
    finally:
        if stub:
            sys.modules.pop("triton", None)
            sys.modules.pop("triton.language", None)

    def rms_forward(self, input, output=None):
        """Same math as rmsnorm_kernel: fp32 mean of squares over the last dim, rsqrt(var + eps), times weight."""
        x = input.float()
        out = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        if self.weight is not None:
            out = out * self.weight.float()
        return out.to(input.dtype)

    if stub:
        trn.TritonRMSNorm.forward = rms_forward

    def cache_init(self, cache_dir=os.path.join(LIMIX_SRC, "_unused_cache")):
        self.cache_dir = cache_dir                               # no folder is created; the cache is off

    v1p.LimiXPredictor.CacheManager.__init__ = cache_init

    # Speed only, same output: the Yeo-Johnson lambda of a column depends only on the column values. The 4 'power'
    # members of the config fit it on the same columns, and the features (unlike y) are the same in every permutation,
    # so the lambda search (about 2/3 of the run time) is memoised by the exact column bytes.
    from ldm_limix.inference.v1_0 import preprocess as v1pre
    yj_orig = v1pre.RobustPowerTransformer._yeo_johnson_optimize
    yj_cache: dict = {}

    def yj_cached(self, x):
        key = (x.dtype.str, x.shape, x.tobytes())
        if key not in yj_cache:
            yj_cache[key] = yj_orig(self, x)
        return yj_cache[key]

    v1pre.RobustPowerTransformer._yeo_johnson_optimize = yj_cached
    _STATE["yj_cache"] = yj_cache

    from huggingface_hub import hf_hub_download
    path = hf_hub_download(HF_REPO, HF_FILE, revision=HF_REVISION)
    _STATE["ckpt"] = torch.load(path, map_location="cpu", weights_only=False)   # official checkpoint, loaded once
    _STATE["path"] = path
    _STATE["config"] = os.path.join(LIMIX_SRC, "ldm_limix", "config", CONFIG_NAME)
    _STATE["predictors"] = {}
    _STATE["torch"] = torch
    return _STATE


def _predictor(seed: int, device: str):
    """One LimiXPredictor per (seed, device) and process. Its weights and seeds do not change between calls."""
    st = _patch()
    key = (int(seed), str(device))
    if key not in st["predictors"]:
        torch = st["torch"]
        from ldm_limix import LimiXPredictor
        with contextlib.redirect_stdout(io.StringIO()):
            st["predictors"][key] = LimiXPredictor(device=torch.device(device), model_path=st["path"],
                                                   inference_config=st["config"], seed=int(seed), ckpt=st["ckpt"])
    return st["predictors"][key]


class LimiXRegressor:
    def __init__(self, seed: int, device: str):
        self.seed, self.device = seed, device

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=np.float32)
        self.y_ = np.asarray(y, dtype=np.float32).ravel()
        return self

    def predict(self, X):
        m = _predictor(self.seed, self.device)
        with contextlib.redirect_stdout(io.StringIO()):
            p = m.predict(self.X_, self.y_, np.asarray(X, dtype=np.float32), task_type="Regression")
        return np.asarray(p, dtype=np.float32).ravel()


def make_regressor(seed: int, device: str):
    return LimiXRegressor(seed, device)
