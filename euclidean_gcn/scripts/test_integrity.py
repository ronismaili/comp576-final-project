"""Integrity checks for the Euclidean GCN arm (no patient-level output; prints pass/fail and aggregate counts).

  1. Leakage: for every graph of every fold, the encoder input contains only training edges; validation/test edges are
     absent from it; fixed validation/test non-edges are real non-edges and never appear in the training-negative pool.
  2. Subjects: train / validation / test subjects of every fold are disjoint (all visits of a subject stay together),
     and every recording is a test graph in exactly one fold.
  3. Saved runs: result.json agrees with curves.csv (best epoch = first maximum of 0.5 * (val AUC + val AP);
     validation scores at the best epoch match), and the training budget was respected.
  4. Reload: the saved best_model.pth reproduces the stored validation scores.
  5. Clipping switch: set_unit_ball() really turns the upstream rescaling on and off, in either order.

Run (repo root):  euclidean_gcn\\.venv\\Scripts\\python.exe euclidean_gcn\\scripts\\test_integrity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gcn_lib as L   # noqa: E402
import torch   # noqa: E402

RUNS = Path(__file__).resolve().parents[1] / "runs" / "gcn"
FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'ok' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def pairs(a: np.ndarray) -> set:
    return set(map(tuple, np.asarray(a).tolist()))


def test_leakage_and_subjects() -> None:
    print("1-2. leakage and subject disjointness (all folds, both cohorts)")
    cfg = L.load_config()
    adj, man, spl = L.load_dataset(cfg, "Alpha")
    test_rows: list[int] = []
    bad_leak = bad_neg = bad_pool = bad_count = 0
    n_graphs = 0
    for k in range(1, cfg["splits"]["n_folds"] + 1):
        fg = L.fold_graphs(man, spl, k)                       # also asserts train/val/test subject disjointness
        test_rows += fg.test
        for r in fg.train + fg.val + fg.test:
            g = L.build_graph(adj, r, cfg["edges"])
            n_graphs += 1
            full = adj[r]
            edges = pairs(np.argwhere(np.triu(full, 1) == 1))
            a = g["adj_train_norm"].to_dense().numpy() if g["adj_train_norm"].is_sparse else np.asarray(g["adj_train_norm"])
            enc = pairs(np.argwhere(np.triu(a - np.diag(np.diag(a)), 1) != 0))
            tr, va, te = pairs(g["train_pos"]), pairs(g["val_pos"]), pairs(g["test_pos"])
            vn, tn, pool = pairs(g["val_neg"]), pairs(g["test_neg"]), pairs(g["neg_pool"])
            bad_leak += (enc != tr) + bool(enc & (va | te)) + bool((tr | va | te) - edges) + bool(tr & va or tr & te or va & te)
            bad_neg += bool((vn | tn) & edges) + bool(vn & tn)
            bad_pool += bool(pool & (vn | tn)) + bool(pool & edges)
            bad_count += (len(tr), len(va), len(te)) != (170, 10, 20) or len(vn) != 10 or len(tn) != 20
    check("encoder input = training edges only; held-out edges absent", bad_leak == 0, f"{n_graphs} graphs, {bad_leak} problems")
    check("validation/test non-edges are true non-edges and disjoint", bad_neg == 0, f"{bad_neg} problems")
    check("training-negative pool excludes held-out non-edges and all edges", bad_pool == 0, f"{bad_pool} problems")
    check("every graph has 170 / 10 / 20 train / validation / test edges", bad_count == 0, f"{bad_count} problems")
    check("every recording is a test graph in exactly one fold",
          sorted(test_rows) == list(range(len(man))), f"{len(test_rows)} test graphs for {len(man)} recordings")


def test_saved_runs() -> None:
    print("3-4. saved runs: consistency with curves, and reload")
    results = sorted(RUNS.rglob("result.json"))
    check("grid is complete (40 runs)", len(results) == 40, f"{len(results)} found")
    bad_best = bad_val = bad_budget = bad_status = 0
    for f in results:
        r = json.loads(f.read_text(encoding="utf-8"))
        c = pd.read_csv(f.parent / "curves.csv")
        v = c[c.split == "val"].reset_index(drop=True)
        score = 0.5 * (v.roc_auc + v.ap)
        first_max = int(v.epoch[score.values.argmax()])
        bad_best += first_max != r["best_epoch"]
        at_best = v[v.epoch == r["best_epoch"]].iloc[0]
        bad_val += abs(at_best.roc_auc - r["val"]["roc_auc"]) > 1e-9 or abs(at_best.ap - r["val"]["ap"]) > 1e-9
        # early stopping fires at the first epoch with (epochs since best) >= patience AND epoch > min_epochs
        b = r["budget"]
        expected = min(b["epochs"], max(r["best_epoch"] + b["patience"], b["min_epochs"] + 1))
        bad_budget += not (r["epochs_run"] == int(v.epoch.max()) == expected)
        bad_status += r["status"] != "ok"
    check("best epoch = first maximum of 0.5 * (val AUC + val AP)", bad_best == 0, f"{bad_best} runs differ")
    check("stored validation scores equal the curve at the best epoch", bad_val == 0, f"{bad_val} runs differ")
    check("stopped exactly at min(budget, max(best + patience, min_epochs + 1))", bad_budget == 0, f"{bad_budget} runs differ")
    check("every run has status ok", bad_status == 0, f"{bad_status} runs not ok")

    # reload one noball and one ball run and re-score the validation edges
    cfg = L.load_config()
    for sub in ("alpha/VCI+MCI/noball/fold3", "theta/VCI/noball/fold2", "alpha/VCI+MCI/ball/fold2"):
        d = RUNS / sub
        r = json.loads((d / "result.json").read_text(encoding="utf-8"))
        adj, man, spl = L.load_dataset(cfg, r["band"].capitalize())
        fg = L.fold_graphs(man, spl, r["fold"], tuple(r["cohorts"]))
        vg = [L.build_graph(adj, x, cfg["edges"]) for x in fg.val]
        model, _ = L.build_model(r["settings"], 90, r["dim"], r["seed"], unit_ball=r["unit_ball"])
        model.load_state_dict(torch.load(d / "best_model.pth", map_location="cpu", weights_only=True))
        m, _ = L.evaluate(model, L.make_loss(r["settings"]["loss"], r["settings"]["margin"]), vg, "val_pos", "val_neg")
        d_auc = abs(m["roc_auc"] - r["val"]["roc_auc"])
        check(f"reload reproduces validation AUC ({sub})", d_auc < 1e-6, f"difference {d_auc:.1e}")


def test_unit_ball_switch() -> None:
    print("5. clipping switch")
    cfg = L.load_config()
    s = dict(cfg["sweep"]["baseline"])
    h = torch.tensor([[3.0, 4.0, 0.0]])
    idx = torch.tensor([[0, 0]])
    outs = []
    for flag in (True, False, True, False):
        model, _ = L.build_model(s, 90, 3, 0, unit_ball=flag)
        x = h.clone()
        model.decode(x, idx)
        outs.append(float(x.norm()))
    check("on / off / on / off gives norm 1 / 5 / 1 / 5 after decode", np.allclose(outs, [1, 5, 1, 5]), str([round(o, 3) for o in outs]))


def main() -> int:
    torch.set_num_threads(4)
    test_leakage_and_subjects()
    test_saved_runs()
    test_unit_ball_switch()
    print("\nALL CHECKS PASSED" if not FAILS else f"\n{len(FAILS)} CHECK(S) FAILED: {FAILS}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
