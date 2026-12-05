"""Run the HGCN arm with FHNN's shared data, patient folds, edge pairs and metrics.

Usage (repository root): uv run python HGCN/scripts/A1_01_link_prediction.py [--config HGCN/config/A1_01_link_prediction.yaml] [--check]
All patient-level outputs are written beneath ignored HGCN/results/. No clinical labels
are encoder inputs. Settings are frozen before training; test scores are computed
only after every configured checkpoint has been selected on validation data.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

HGCN_ROOT = Path(__file__).resolve().parent.parent
ROOT = HGCN_ROOT.parent
SHARED_ROOT = ROOT / "VCI_FHNN"
UPSTREAM_ROOT = HGCN_ROOT / "fhnn_vci_public"
sys.path.insert(0, str(SHARED_ROOT))
sys.path.insert(0, str(SHARED_ROOT / "scripts"))
from src import fhnn_data as shared

# Use our existing checkout, without changing Yash's source files or environment.
shared.FHNN = UPSTREAM_ROOT
shared.add_fhnn_to_path()
from aim1_train_fold import LearnedFermiDirac, evaluate, lorentz_error, make_loss, patch_hidden_dim
import aim1_eval as reference
from layers.layers import FermiDiracDecoder
from models.encoders import HGCN
from optim.radam import RiemannianAdam

if not Path(sys.modules[HGCN.__module__].__file__).resolve().is_relative_to(UPSTREAM_ROOT):
    raise ImportError("Restart the kernel: the encoder resolved to another upstream checkout")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_config(path=HGCN_ROOT / "config/A1_01_link_prediction.yaml"):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    study, model, train, ev, runtime = (cfg[k] for k in ("study", "model", "training", "evaluation", "runtime"))
    common = yaml.safe_load((ROOT / study["shared_config"]).read_text())
    for key in ("bands", "folds", "seeds"):
        if not study[key] or len(study[key]) != len(set(study[key])):
            raise ValueError(f"study.{key} must be a nonempty list without duplicates")
    if not set(study["bands"]) <= set(shared.BAND_NAMES.values()):
        raise ValueError("Unknown frequency band")
    if not set(study["folds"]) <= set(range(1, common["splits"]["n_folds"] + 1)):
        raise ValueError("Unknown patient fold")
    if model["curvature"] >= 0 or model["intrinsic_dim"] < 1 or model["hidden_dim"] < 2 or model["num_layers"] < 2:
        raise ValueError("Invalid hyperbolic model dimensions or curvature")
    if train["loss"] not in ("margin", "bce") or not 0 < train["margin"] < 1:
        raise ValueError("Use margin/BCE loss and a probability margin between zero and one")
    if train["selection"] != "mean_validation_auc_ap":
        raise ValueError("Checkpoint selection must match FHNN's mean validation AUC/AP")
    if not 0 <= train["dropout"] < 1 or train["learning_rate"] <= 0 or train["decoder_t"] <= 0:
        raise ValueError("Invalid learning rate, dropout, or decoder temperature")
    if not 0 <= train["min_epochs"] <= train["epochs"] or min(train["patience"], train["batch_size"], train["negative_ratio"]) < 1:
        raise ValueError("Invalid training budget")
    if runtime["dtype"] not in ("float32", "float64") or runtime["threads"] < 1 or ev["bootstrap_samples"] < 1:
        raise ValueError("Invalid runtime or bootstrap settings")
    if model["curvature"] != -1.0:
        raise ValueError("This aligned pipeline uses fixed curvature -1, matching FHNN")
    if not (ROOT / runtime["output_root"]).resolve().is_relative_to(HGCN_ROOT / "results"):
        raise ValueError("Patient-level outputs must stay under the ignored HGCN/results directory")
    return cfg, common


def initialize(cfg, seed):
    torch.set_num_threads(cfg["runtime"]["threads"])
    torch.set_default_dtype(getattr(torch, cfg["runtime"]["dtype"]))
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class HGCNModel(torch.nn.Module):
    def __init__(self, cfg, n_regions):
        super().__init__()
        m, t = cfg["model"], cfg["training"]
        self.register_buffer("c", torch.tensor([-m["curvature"]]))
        patch_hidden_dim()
        args = SimpleNamespace(
            manifold="Hyperboloid", task="lp", feat_dim=n_regions + 1,
            dim=m["intrinsic_dim"] + 1, hidden_dim=m["hidden_dim"],
            num_layers=m["num_layers"], act=m["activation"], c=float(self.c[0]),
            dropout=t["dropout"], bias=int(m["bias"]), use_att=0, local_agg=0,
            cuda=-1, device="cpu",
        )
        self.encoder = HGCN(self.c, args)
        self.dc = (LearnedFermiDirac.build(t["decoder_r"], t["decoder_t"]) if t["learn_decoder"]
                   else FermiDiracDecoder(r=t["decoder_r"], t=t["decoder_t"]))

    def encode(self, features, adjacency):
        x = torch.cat((torch.zeros_like(features[:, :1]), features), dim=1)
        h = self.encoder.encode(x, adjacency)
        if not torch.isfinite(h).all():
            raise FloatingPointError("Non-finite HGCN embedding")
        return h

    def decode(self, h, pairs):
        d2 = self.encoder.manifold.sqdist(h[pairs[:, 0]], h[pairs[:, 1]], self.c)
        return self.dc(d2).reshape(-1)


def load_graphs(cfg, common, band):
    adj, man, spl = shared.load_dataset(common, band)
    n = common["data"]["n_rois"]
    if adj.shape != (common["data"]["expected_recordings"], n, n):
        raise ValueError("Shared adjacency shape disagrees with the study")
    if man.file.duplicated().any() or spl.subject_key.duplicated().any() or not np.array_equal(man.row, np.arange(len(adj))):
        raise ValueError("Shared manifest row order or patient identities are ambiguous")
    if not set(man.subject_key) == set(spl.subject_key) or len(spl) != common["data"]["expected_subjects"]:
        raise ValueError("Shared patient assignments do not cover the recordings")
    if not np.isin(adj, [0, 1]).all() or not np.array_equal(adj, adj.transpose(0, 2, 1)):
        raise ValueError("Expected symmetric binary graphs")
    if np.diagonal(adj, axis1=1, axis2=2).any() or not (adj.sum((1, 2)) == 2 * common["data"]["top_k_edges"]).all():
        raise ValueError("Unexpected diagonal or retained edge count")
    dtype = getattr(torch, cfg["runtime"]["dtype"])
    graphs = [shared.build_graph(adj, row, common["edges"]) for row in range(len(adj))]
    for g in graphs:
        g["features"] = g["features"].to(dtype)
        g["adj_train_norm"] = g["adj_train_norm"].to(dtype).coalesce()
        # The shared normalizer emits float32 sparse values; preserve identical inputs.
        es = shared.split_edges(adj[g["row"]], g["row"], **{
            "val_prop": common["edges"]["val_prop"], "test_prop": common["edges"]["test_prop"],
            "split_seed": common["edges"]["split_seed"],
        })
        hidden = np.vstack((es.val_pos, es.test_pos))
        visible = np.zeros((n, n))
        visible[es.train_pos[:, 0], es.train_pos[:, 1]] = 1
        visible += visible.T
        assert not visible[hidden[:, 0], hidden[:, 1]].any()
        for key in ("val_neg", "test_neg", "neg_pool"):
            pairs = g[key].numpy()
            assert not adj[g["row"], pairs[:, 0], pairs[:, 1]].any()
        assert np.allclose(g["adj_train_norm"].to_dense().sum(1).numpy(), 1)
    for fold in cfg["study"]["folds"]:
        fg = shared.fold_graphs(man, spl, fold)
        if min(len(fg.train), len(fg.val), len(fg.test)) == 0:
            raise ValueError("An empty patient partition cannot be evaluated")
    return adj, man, spl, graphs


def check(cfg, common):
    initialize(cfg, cfg["study"]["seeds"][0])
    for band in cfg["study"]["bands"]:
        _, man, spl, graphs = load_graphs(cfg, common, band)
        fg = shared.fold_graphs(man, spl, cfg["study"]["folds"][0])
        model = HGCNModel(cfg, common["data"]["n_rois"])
        g = graphs[fg.train[0]]
        h = model.encode(g["features"], g["adj_train_norm"])
        loss = make_loss(cfg["training"]["loss"], cfg["training"]["margin"])(
            model.decode(h, g["train_pos"]), model.decode(h, g["train_eval_neg"]))
        loss.backward()
        assert torch.isfinite(loss) and any(p.grad is not None for p in model.parameters())
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert h.shape == (common["data"]["n_rois"], cfg["model"]["intrinsic_dim"] + 1)
        assert lorentz_error(model, [g]) <= 1e-3
        print(f"{band}: {len(graphs)} graphs / {len(spl)} subjects; shared pairs, folds and gradients checked", flush=True)


def train_fold(cfg, common, graphs, man, spl, band, fold, seed, out, fold_assignment=None):
    """Train one fold; an explicit assignment supports controlled cohort ablations."""
    initialize(cfg, seed)
    t = cfg["training"]
    fg = fold_assignment if fold_assignment is not None else shared.fold_graphs(man, spl, fold)
    train_g, val_g = [graphs[i] for i in fg.train], [graphs[i] for i in fg.val]
    model = HGCNModel(cfg, common["data"]["n_rois"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    groups = [
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and "bias" not in n and not n.startswith("dc.")], "weight_decay": t["weight_decay"]},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and ("bias" in n or n.startswith("dc."))], "weight_decay": 0.0},
    ]
    opt = RiemannianAdam(params=groups, lr=t["learning_rate"], stabilize=10)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=t["lr_reduce_freq"] or t["epochs"], gamma=0.5)
    loss_fn = make_loss(t["loss"], t["margin"])
    best_score, best_epoch, best_state, stale, history = -float("inf"), 0, None, 0, []
    start = time.perf_counter()
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        rng = np.random.default_rng([seed, epoch])
        order, losses = rng.permutation(len(train_g)), []
        for offset in range(0, len(order), t["batch_size"]):
            opt.zero_grad()
            positives, negatives = [], []
            for j in order[offset:offset + t["batch_size"]]:
                g = train_g[j]
                h = model.encode(g["features"], g["adj_train_norm"])
                n_neg = len(g["train_pos"]) * t["negative_ratio"]
                neg = g["neg_pool"][torch.as_tensor(rng.integers(0, len(g["neg_pool"]), n_neg))]
                positives.append(model.decode(h, g["train_pos"]))
                negatives.append(model.decode(h, neg))
            loss = loss_fn(torch.cat(positives), torch.cat(negatives))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss: {band}, fold {fold}, epoch {epoch}")
            loss.backward()
            if t["grad_clip"]:
                for p in model.parameters():
                    torch.nn.utils.clip_grad_norm_(p, t["grad_clip"], error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        val, _ = evaluate(model, loss_fn, val_g, "val_pos", "val_neg")
        if not all(np.isfinite(val[k]) for k in ("roc_auc", "ap", "loss")):
            raise FloatingPointError("Non-finite validation metric")
        score = (val["roc_auc"] + val["ap"]) / 2
        history.append({"epoch": epoch, "train_loss": np.mean(losses), "val_loss": val["loss"],
                        "val_roc_auc": val["roc_auc"], "val_ap": val["ap"], "selection_score": score})
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 25 == 0:
            print(f"{band} seed {seed} fold {fold}: epoch {epoch}, val AUC {val['roc_auc']:.4f}, AP {val['ap']:.4f}", flush=True)
        if stale >= t["patience"] and epoch > t["min_epochs"]:
            break
    model.load_state_dict(best_state)
    val, _ = evaluate(model, loss_fn, val_g, "val_pos", "val_neg")
    error = lorentz_error(model, val_g)
    if error > 1e-3:
        raise FloatingPointError(f"Hyperboloid constraint error {error}")
    out.mkdir(parents=True)
    torch.save(best_state, out / "checkpoint.pt")
    hist = pd.DataFrame(history)
    hist.to_csv(out / "history.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(hist.epoch, hist.train_loss, label="Training")
    axes[0].plot(hist.epoch, hist.val_loss, label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Loss", title=f"{band}, fold {fold}")
    axes[0].legend()
    axes[1].plot(hist.epoch, hist.val_roc_auc, label="ROC-AUC")
    axes[1].plot(hist.epoch, hist.val_ap, label="AP")
    axes[1].set(xlabel="Epoch", ylabel="Mean over validation graphs", ylim=(0, 1))
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=150)
    plt.close(fig)
    result = {"band": band, "seed": seed, "fold": fold, "best_epoch": best_epoch,
              "epochs_run": epoch, "n_parameters": n_params, "validation": val,
              "n_graphs": {"train": len(fg.train), "val": len(fg.val), "test": len(fg.test)},
              "constraint_max_error": error, "elapsed_seconds": time.perf_counter() - start,
              "test_evaluated": False}
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{band} fold {fold} selected epoch {best_epoch}; {epoch} epochs, {result['elapsed_seconds']:.1f}s", flush=True)
    return result


def summarize(per_graph, man, cfg, n_params):
    """Same graph mean and graph/subject bootstrap helpers as FHNN; paired comparisons."""
    summaries, differences = [], []
    for (band, seed), table in per_graph.groupby(["band", "seed"], sort=False):
        rng = np.random.default_rng(cfg["evaluation"]["bootstrap_seed"])
        base = man.set_index("row").loc[sorted(table.row.unique())]
        subsets = {"all": np.ones(len(base), bool), "VCI": base.cohort.eq("VCI").to_numpy(), "MCI": base.cohort.eq("MCI").to_numpy()}
        for cohort, site in base.groupby(["cohort", "site"]).groups:
            subsets[f"{cohort}_{site}"] = (base.cohort.eq(cohort) & base.site.eq(site)).to_numpy()
        for subset, mask in subsets.items():
            rows = base.index[mask]
            if not len(rows):
                continue
            subjects = base.loc[rows, "subject_key"].to_numpy()
            idx, weights = reference.make_resamples(subjects, cfg["evaluation"]["bootstrap_samples"], rng)
            values, boots = {}, {}
            for method in table.method.unique():
                metrics = table[table.method.eq(method)].set_index("row").loc[rows]
                result = {"band": band, "seed": int(seed), "method": method, "subset": subset,
                          "n_graphs": len(rows), "n_subjects": len(set(subjects)),
                          "n_parameters": n_params if method == "hgcn" else None}
                for name in ("roc_auc", "ap"):
                    v = metrics[name].to_numpy()
                    values[method, name] = v
                    bg = reference.boot_means(v, idx, None)
                    bs = reference.boot_means(v, None, weights)
                    boots[method, name] = bg, bs
                    result[name] = float(v.mean())
                    result[f"{name}_ci_lo"], result[f"{name}_ci_hi"] = reference.ci(bg)
                    result[f"{name}_subjectboot_ci_lo"], result[f"{name}_subjectboot_ci_hi"] = reference.ci(bs)
                summaries.append(result)
            for comparator in ("template", "CN", "AA"):
                d = {"band": band, "seed": int(seed), "A": "hgcn", "B": comparator, "subset": subset}
                for name in ("roc_auc", "ap"):
                    d[f"diff_{name}"] = float((values["hgcn", name] - values[comparator, name]).mean())
                    d[f"diff_{name}_ci_lo"], d[f"diff_{name}_ci_hi"] = reference.ci(boots["hgcn", name][0] - boots[comparator, name][0])
                    d[f"diff_{name}_subjectboot_ci_lo"], d[f"diff_{name}_subjectboot_ci_hi"] = reference.ci(boots["hgcn", name][1] - boots[comparator, name][1])
                differences.append(d)
    return pd.DataFrame(summaries), pd.DataFrame(differences)


def run_experiment(config_path=HGCN_ROOT / "config/A1_01_link_prediction.yaml"):
    cfg, common = read_config(config_path)
    check(cfg, common)
    output = ROOT / cfg["runtime"]["output_root"] / f"run_{uuid4().hex[:10]}"
    output.mkdir(parents=True)
    (output / "hgcn.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (output / "shared_study_config.yaml").write_text(yaml.safe_dump(common, sort_keys=False))
    sources = {(str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)): sha256(p) for p in [Path(__file__).resolve(), Path(config_path).resolve(), ROOT / cfg["study"]["shared_config"], ROOT / "uv.lock"]}
    for p in list((UPSTREAM_ROOT).rglob("*.py")) + [SHARED_ROOT / "src/fhnn_data.py", SHARED_ROOT / "scripts/aim1_train_fold.py", SHARED_ROOT / "scripts/aim1_eval.py"]:
        sources[str(p.relative_to(ROOT))] = sha256(p)
    for p in shared.INTERIM.glob("*"):
        if p.is_file() and p.suffix in (".npy", ".csv", ".txt"):
            sources[str(p.relative_to(ROOT))] = sha256(p)
    provenance = {"sha256": sources, "versions": {name: importlib.metadata.version(name) for name in ("torch", "numpy", "scipy", "pandas", "scikit-learn", "geoopt", "pyyaml")},
                  "checkpoint_selection": "mean validation graph ROC-AUC and AP", "test_evaluated": False,
                  "comparison": "FHNN cfg00-style baseline budget; HGCN is not hyperparameter-tuned"}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    prepared, runs = {}, []
    for band in cfg["study"]["bands"]:
        initialize(cfg, cfg["study"]["seeds"][0])
        adj, man, spl, graphs = load_graphs(cfg, common, band)
        prepared[band] = adj, man, spl, graphs
        np.savez_compressed(output / f"{band.lower()}_edge_splits.npz", **{
            key: np.stack([g[key].numpy() for g in graphs])
            for key in ("train_pos", "train_eval_neg", "val_pos", "val_neg", "test_pos", "test_neg")})
        for seed in cfg["study"]["seeds"]:
            for fold in cfg["study"]["folds"]:
                folder = output / band.lower() / f"seed{seed}" / f"fold{fold}"
                runs.append(train_fold(cfg, common, graphs, man, spl, band, fold, seed, folder))
    # This marker is written BEFORE test scoring. No test curve or model search follows.
    (output / "selected_checkpoints.json").write_text(json.dumps(runs, indent=2) + "\n")
    if not cfg["evaluation"]["evaluate_test"]:
        print(f"Validation-only run saved to {output}", flush=True)
        return output
    print("All checkpoints selected. Starting held-out test evaluation.", flush=True)
    per_graph, per_pair = [], []
    for run in runs:
        band, fold, seed = run["band"], run["fold"], run["seed"]
        adj, man, spl, graphs = prepared[band]
        fg = shared.fold_graphs(man, spl, fold)
        model = HGCNModel(cfg, common["data"]["n_rois"])
        folder = output / band.lower() / f"seed{seed}" / f"fold{fold}"
        model.load_state_dict(torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True))
        model.eval()
        refs = reference.score_references(adj, man, fg, common["edges"])
        embeddings = []
        for row in fg.test:
            g = graphs[row]
            with torch.no_grad():
                h = model.encode(g["features"], g["adj_train_norm"])
                pos, neg = model.decode(h, g["test_pos"]).numpy(), model.decode(h, g["test_neg"]).numpy()
            embeddings.append(h.numpy())
            predictions = {"hgcn": (pos, neg), **refs[row]}
            for method, (positive, negative) in predictions.items():
                auc, ap = reference.graph_metrics(positive, negative)
                per_graph.append({"band": band, "seed": seed, "fold": fold, "row": row, "method": method,
                                  "subject_key": man.loc[row, "subject_key"], "cohort": man.loc[row, "cohort"],
                                  "site": man.loc[row, "site"], "roc_auc": auc, "ap": ap})
                for truth, pairs, scores in [(1, g["test_pos"].numpy(), positive), (0, g["test_neg"].numpy(), negative)]:
                    per_pair.extend({"band": band, "seed": seed, "fold": fold, "row": row, "method": method,
                                     "i": int(i), "j": int(j), "label": truth, "score": float(score)}
                                    for (i, j), score in zip(pairs, scores))
        np.savez_compressed(folder / "test_embeddings.npz", rows=np.array(fg.test), embeddings=np.stack(embeddings))
        test_rows = pd.DataFrame([r for r in per_graph if r["band"] == band and r["seed"] == seed and r["fold"] == fold and r["method"] == "hgcn"])
        run["test"] = test_rows[["roc_auc", "ap"]].mean().to_dict()
        run["test_evaluated"] = True
        (folder / "metrics.json").write_text(json.dumps(run, indent=2) + "\n")
    metrics = pd.DataFrame(per_graph)
    metrics.to_csv(output / "per_graph.csv", index=False)
    pd.DataFrame(per_pair).to_csv(output / "per_pair.csv", index=False)
    summary, differences = summarize(metrics, man, cfg, runs[0]["n_parameters"])
    summary.to_csv(output / "summary.csv", index=False)
    differences.to_csv(output / "paired_differences.csv", index=False)
    metrics.groupby(["band", "seed", "method", "fold"])[["roc_auc", "ap"]].mean().reset_index().to_csv(output / "per_fold.csv", index=False)
    # Verify reference scores against the archived FHNN report when all five folds were run.
    comparison = [summary.assign(source="current_aligned_run")]
    checks = []
    if set(cfg["study"]["folds"]) == set(range(1, common["splits"]["n_folds"] + 1)):
        for band in cfg["study"]["bands"]:
            prior = shared.band_path(SHARED_ROOT / "results/aim1", common, band) / "aim1_fhnn_summary.csv"
            if prior.exists():
                old = pd.read_csv(prior)
                now = summary[summary.band.eq(band) & summary.seed.eq(cfg["study"]["seeds"][0])]
                merged = now[now.method.isin(["template", "CN", "AA"])].merge(old, on=["method", "subset"], suffixes=("_new", "_old"), validate="one_to_one")
                matched = len(merged) == 21 and all(np.allclose(merged[f"{m}_new"], merged[f"{m}_old"], atol=1e-10, rtol=0) for m in ("roc_auc", "ap"))
                checks.append({"band": band, "archived_reference_scores_match": bool(matched)})
                if matched:
                    comparison.append(old[old.method.isin(["fhnn_cfg00", "fhnn_tuned"])].assign(band=band, seed=0, source="archived_fhnn_report"))
    pd.concat(comparison, ignore_index=True).to_csv(output / "comparison.csv", index=False)
    (output / "alignment_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    provenance["test_evaluated"] = True
    provenance["elapsed_seconds"] = sum(r["elapsed_seconds"] for r in runs)
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(summary[summary.method.eq("hgcn") & summary.subset.isin(["all", "VCI", "MCI"])][["band", "seed", "subset", "n_graphs", "roc_auc", "roc_auc_ci_lo", "roc_auc_ci_hi", "ap"]].to_string(index=False), flush=True)
    print(f"Saved run: {output}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HGCN_ROOT / "config/A1_01_link_prediction.yaml")
    parser.add_argument("--check", action="store_true", help="Check inputs and a gradient step without training or test scoring")
    args = parser.parse_args()
    if args.check:
        config, common = read_config(args.config)
        check(config, common)
    else:
        run_experiment(args.config)
