"""Template and harness check for scripts/aim2_tfm.py: plain ridge (not a TFM). Not a result; do not report it.

An adapter needs INFO and make_regressor(seed, device). Load the weights once per process (module-level cache)
when the library allows it, because aim2_tfm.py calls make_regressor once per fold and per permutation.
"""

from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

INFO = {"package": "scikit-learn", "checkpoint": None, "license": "BSD-3-Clause", "note": "harness check only"}


def make_regressor(seed: int, device: str):
    return make_pipeline(StandardScaler(), Ridge(alpha=100.0))
