"""Check that the copied loss/metric/evaluate functions equal the FHNN harness originals on random inputs.

Run (repo root):  euclidean_gcn\\.venv\\Scripts\\python.exe euclidean_gcn\\scripts\\test_equivalence.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gcn_lib as L   # noqa: E402
import torch   # noqa: E402

import scripts.aim1_train_fold as H   # noqa: E402  (the FHNN harness; VCI_FHNN is on sys.path via gcn_lib)


def main() -> int:
    rng = np.random.default_rng(0)
    ok = True
    for kind in ("margin", "bce"):
        for ratio in (1, 5):
            n = 40
            pos = torch.tensor(rng.uniform(0.05, 0.95, n), dtype=torch.float32)
            neg = torch.tensor(rng.uniform(0.05, 0.95, n * ratio), dtype=torch.float32)
            f_mine, f_orig = L.make_loss(kind, 0.5), H.make_loss(kind, 0.5)
            d_loss = abs(float(f_mine(pos, neg)) - float(f_orig(pos, neg)))
            m_mine, m_orig = L.pair_metrics(f_mine, pos, neg[:n]), H.pair_metrics(f_orig, pos, neg[:n])
            d_met = max(abs(m_mine[k] - m_orig[k]) for k in m_orig if not np.isnan(m_orig[k]))
            good = d_loss < 1e-9 and d_met < 1e-9
            ok &= good
            print(f"loss={kind:6s} neg_ratio={ratio}: |dloss|={d_loss:.1e} |dmetrics|={d_met:.1e}  {'OK' if good else 'DIFFERENT'}")

    # evaluate() on a real graph with an untrained model must also agree
    cfg = L.load_config()
    adj, man, spl = L.load_dataset(cfg, "Alpha")
    fg = L.fold_graphs(man, spl, 1)
    graphs = [L.build_graph(adj, r, cfg["edges"]) for r in fg.val[:3]]
    s = dict(cfg["sweep"]["baseline"])
    torch.manual_seed(0)
    model, _ = L.build_model(s, 90, 3, 0)
    loss_fn = L.make_loss("margin", 0.5)
    a, _ = L.evaluate(model, loss_fn, graphs, "val_pos", "val_neg")
    b, _ = H.evaluate(model, loss_fn, graphs, "val_pos", "val_neg")
    d = max(abs(a[k] - b[k]) for k in b if not np.isnan(b[k]))
    ok &= d < 1e-9
    print(f"evaluate() on 3 real validation graphs: max difference {d:.1e}  {'OK' if d < 1e-9 else 'DIFFERENT'}")
    print("\nEQUIVALENT" if ok else "\nNOT EQUIVALENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
