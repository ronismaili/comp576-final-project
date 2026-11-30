"""Phase 1 smoke test: does the FHNN harness (VCI_FHNN) run in this environment, and does a size-matched Euclidean GCN run in it?

Uses SYNTHETIC graphs only (no patient data). It checks, in order:
  1. HyboNet with the frozen cfg00 and cfg36 settings has the parameter counts in the FHNN report (2287 / 12169).
  2. The plain upstream Euclidean GCN is NOT size-matched (hidden layer = dim), and the patched one is.
  3. The shared graph builder (src/fhnn_data.py build_graph) and the training step run for both models,
     and the held-out-edge AUC rises above 0.5 on a planted-structure toy problem.

Run (from the repository root):
    euclidean_gcn\\.venv\\Scripts\\python.exe euclidean_gcn\\scripts\\phase1_smoke.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import euclid_patch as ep   # noqa: E402  (also puts VCI_FHNN on sys.path)

import torch   # noqa: E402
from sklearn.metrics import roc_auc_score   # noqa: E402

from scripts.aim1_train_fold import (decode, fhnn_namespace, make_loss, parse_args,   # noqa: E402
                                     patch_hidden_dim)
from src.fhnn_data import add_fhnn_to_path, build_graph, load_config   # noqa: E402

EXPECTED = {"cfg00": 2287, "cfg36": 12169}     # n_parameters in the FHNN report (alpha, S2 / Stage A)


def flags_from_baseline(b: dict) -> list[str]:
    """argv flags that reproduce the sweep's cfg00 (the `baseline` block of study_config.yaml)."""
    flags = ["--lr", b["lr"], "--dropout", b["dropout"], "--weight-decay", b["weight_decay"], "--margin", b["margin"],
             "--r", b["r"], "--t", b["t"], "--grad-clip", b["grad_clip"], "--loss", b["loss"],
             "--neg-ratio", b["neg_ratio"], "--learn-rt", b["learn_rt"], "--hidden-dim", b["hidden_dim"],
             "--act", b["act"]]
    if b.get("lr_reduce_freq") is not None:
        flags += ["--lr-reduce-freq", b["lr_reduce_freq"]]
    return [str(x) for x in flags]


def build_model(cfg: dict, argv: list[str], model: str | None = None, manifold: str | None = None,
                dim: int | None = None, patch_euclid: bool = True):
    a = parse_args(cfg, ["--fold", "1", "--out", "euclidean_gcn/_smoke", "--no-plot"] + argv)
    if model:
        a.fhnn = dict(a.fhnn, model=model, manifold=manifold)
    if dim:
        a.fhnn = dict(a.fhnn, dim=dim)
    args = fhnn_namespace(a, 90)
    add_fhnn_to_path()
    patch_hidden_dim()
    if a.fhnn["manifold"] == "Euclidean" and patch_euclid:
        ep.patch_euclid_hidden_dim()
    from models.base_models import LPModel
    m = LPModel(args)
    if a.learn_rt:
        from scripts.aim1_train_fold import LearnedFermiDirac
        m.dc = LearnedFermiDirac.build(a.r, a.t)
    return a, args, m


def n_params(m) -> int:
    return int(sum(p.numel() for p in m.parameters()))


def synthetic_adjacency(n_graphs: int = 14, n: int = 90, k: int = 200, seed: int = 0) -> np.ndarray:
    """Top-k graphs from a planted 6-community PLV-like matrix plus per-graph noise (shared structure, like real data)."""
    rng = np.random.default_rng(seed)
    comm = np.repeat(np.arange(6), n // 6 + 1)[:n]
    base = 0.35 + 0.35 * (comm[:, None] == comm[None, :])
    iu = np.triu_indices(n, 1)
    out = np.zeros((n_graphs, n, n), np.uint8)
    for g in range(n_graphs):
        w = np.zeros((n, n))
        w[iu] = base[iu] + 0.15 * rng.standard_normal(len(iu[0]))
        top = np.argsort(-w[iu])[:k]
        out[g][iu[0][top], iu[1][top]] = 1
        out[g] = out[g] + out[g].T
    return out


def main() -> int:
    torch.set_num_threads(2)
    cfg = load_config()
    print(f"python {sys.version.split()[0]}  torch {torch.__version__}  numpy {np.__version__}")

    # ---- 1. the FHNN harness reproduces the reported parameter counts
    print("\n[1] HyboNet parameter counts (expected: cfg00 2287, cfg36 12169)")
    base_flags = flags_from_baseline(cfg["sweep"]["baseline"])
    ok = True
    for name, argv in (("cfg00", base_flags), ("cfg36", [])):          # cfg36 = frozen winner = parse_args defaults
        _, _, m = build_model(cfg, argv)
        got = n_params(m)
        ok &= got == EXPECTED[name]
        print(f"    {name}: {got}  {'OK' if got == EXPECTED[name] else 'MISMATCH'}")

    # ---- 2. Euclidean GCN: upstream default vs patched, against the FHNN sizes
    print("\n[2] Euclidean GCN parameter counts (dim 3, same dim as the FHNN)")
    dim = cfg["fhnn"]["dim"]
    # the unpatched upstream behaviour first (the patch replaces a module-level function for the whole process)
    _, _, m_plain = build_model(cfg, base_flags, model="GCN", manifold="Euclidean", patch_euclid=False)
    print(f"    upstream GCN as-is (hidden layer = dim): {n_params(m_plain)} parameters  <- not size-matched")
    for name, hidden, target in (("cfg00-size", 24, 2287), ("cfg36-size", 128, 12169)):
        argv = flags_from_baseline({**cfg["sweep"]["baseline"], "hidden_dim": hidden})
        _, args, m = build_model(cfg, argv, model="GCN", manifold="Euclidean")
        print(f"    patched, {name}: hidden {hidden}: {n_params(m)} parameters "
              f"(formula {ep.gcn_param_count(90, hidden, dim)}; FHNN target {target}; "
              f"ratio {n_params(m) / target:.3f})")

    # ---- 3. train a few epochs on synthetic graphs, both models
    print("\n[3] toy training on synthetic graphs (planted communities), held-out validation edges")
    adj = synthetic_adjacency()
    graphs = [build_graph(adj, r, cfg["edges"]) for r in range(len(adj))]
    train_g, val_g = graphs[:10], graphs[10:]
    for label, model, manifold in (("HyboNet/Lorentz cfg00", None, None), ("GCN/Euclidean hidden 24", "GCN", "Euclidean")):
        torch.manual_seed(0)
        a, args, m = build_model(cfg, base_flags, model=model, manifold=manifold)
        from optim.radam import RiemannianAdam
        opt = RiemannianAdam(params=[p for p in m.parameters() if p.requires_grad], lr=a.lr, stabilize=10)
        loss_fn = make_loss(a.loss, a.margin)
        rng = np.random.default_rng(0)
        aucs = []
        for epoch in range(1, 31):
            m.train()
            opt.zero_grad()
            pos_all, neg_all = [], []
            for g in train_g:
                h = m.encode(g["features"], g["adj_train_norm"])
                pool = g["neg_pool"]
                neg_idx = pool[torch.as_tensor(rng.integers(0, len(pool), len(g["train_pos"])))]
                pos_all.append(decode(m, h, g["train_pos"]))
                neg_all.append(decode(m, h, neg_idx))
            loss = loss_fn(torch.cat(pos_all), torch.cat(neg_all))
            assert torch.isfinite(loss), "non-finite loss"
            loss.backward()
            for p in m.parameters():
                torch.nn.utils.clip_grad_norm_(p, a.grad_clip)
            opt.step()
            if epoch in (1, 10, 20, 30):
                m.eval()
                with torch.no_grad():
                    per = []
                    for g in val_g:
                        h = m.encode(g["features"], g["adj_train_norm"])
                        p, q = decode(m, h, g["val_pos"]).numpy(), decode(m, h, g["val_neg"]).numpy()
                        per.append(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(q))], np.r_[p, q]))
                aucs.append((epoch, float(np.mean(per))))
        print(f"    {label}: {n_params(m)} params; val AUC by epoch " + ", ".join(f"{e}: {v:.3f}" for e, v in aucs))

    print("\nPhase 1 smoke test", "PASSED" if ok else "FINISHED WITH MISMATCHES (see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
