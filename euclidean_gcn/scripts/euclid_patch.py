"""Helpers that make the original Euclidean GCN size-comparable to the FHNN harness (VCI_FHNN).

Why this is needed: in fhnn_vci_public the Euclidean `get_dim_act` (layers/layers.py) builds the layer
widths as [feat_dim, dim, dim] for num_layers = 2, so the hidden layer has `dim` units. The harness's
`patch_hidden_dim()` only replaces `hyp_layers.get_dim_act_curv` (the hyperbolic encoders), so a plain
`--model GCN --manifold Euclidean` run would give a 90 -> 3 -> 3 network (about 285 parameters), not the
90 -> hidden_dim -> dim network of the FHNN (2287 parameters for cfg00). `patch_euclid_hidden_dim()` fixes that.
"""

from __future__ import annotations

import sys
from pathlib import Path

VCI_FHNN = Path(__file__).resolve().parents[2] / "VCI_FHNN"      # <repo>/VCI_FHNN
if str(VCI_FHNN) not in sys.path:
    sys.path.insert(0, str(VCI_FHNN))


def patch_euclid_hidden_dim() -> None:
    """Give every Euclidean hidden layer `args.hidden_dim` units (last layer stays `args.dim`)."""
    import torch.nn.functional as F
    import models.encoders as enc   # imported `get_dim_act` by name, so patch the name in this module

    def get_dim_act(args):
        act = (lambda x: x) if not args.act else getattr(F, args.act)
        dims = [args.feat_dim] + [args.hidden_dim] * (args.num_layers - 1)
        acts = [act] * (args.num_layers - 1)
        if args.task in ["lp", "rec"]:
            dims += [args.dim]
            acts += [act]
        return dims, acts

    enc.get_dim_act = get_dim_act


def disable_unit_ball() -> None:
    """Remove the upstream Euclidean decoder's in-place rescaling of embeddings into the unit ball.

    Used for all main results. With the rescaling on, validation ROC-AUC peaks at the first epoch and then falls
    (5-fold mean about 0.90, against about 0.975 without it), so the clipped model is reported only as a note.
    """
    set_unit_ball(False)


_ORIGINAL_NORMALIZE = None


def set_unit_ball(on: bool) -> None:
    """Switch the upstream decoder's unit-ball rescaling on or off. Reversible, so the setting of the model being
    built always wins, even if an earlier model in the same process used the other setting."""
    global _ORIGINAL_NORMALIZE
    from manifolds.euclidean import Euclidean
    if _ORIGINAL_NORMALIZE is None:
        _ORIGINAL_NORMALIZE = Euclidean.normalize
    Euclidean.normalize = _ORIGINAL_NORMALIZE if on else (lambda self, p: p)


def gcn_param_count(feat_dim: int, hidden: int, dim: int, bias: bool = True) -> int:
    """Parameters of the 2-layer GCN: feat_dim -> hidden -> dim."""
    b = 1 if bias else 0
    return feat_dim * hidden + b * hidden + hidden * dim + b * dim
