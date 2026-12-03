"""Controlled VCI-only versus VCI+MCI training, with identical VCI evaluation.

Usage from the repository root:
    uv run python HGCN/scripts/A1_02_mci_augmentation.py --check
    uv run python HGCN/scripts/A1_02_mci_augmentation.py

Both arms are trained fresh with the unchanged HGCN baseline settings. VCI-only
validation selects checkpoints; every configured checkpoint is selected before
test scoring. Existing baseline runs and shared patient/edge assignments stay fixed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
import yaml

import A1_01_link_prediction as hgcn
ARMS = ("vci_only", "vci_plus_mci")


def read_config(path=hgcn.HGCN_ROOT / "config/A1_02_mci_augmentation.yaml"):
    path = Path(path).resolve()
    spec = yaml.safe_load(path.read_text())
    cfg, common = hgcn.read_config(hgcn.ROOT / spec["base_config"])
    if spec["arms"] != list(ARMS) or spec["validation_cohort"] != "VCI" or spec["test_cohort"] != "VCI":
        raise ValueError("This comparison requires both declared arms and VCI-only validation/testing")
    if sorted(spec["folds"]) != list(range(1, common["splits"]["n_folds"] + 1)):
        raise ValueError("Use every shared fold exactly once")
    if not spec["bands"] or len(set(spec["bands"])) != len(spec["bands"]) or not set(spec["bands"]) <= set(hgcn.shared.BAND_NAMES.values()):
        raise ValueError("Invalid band selection")
    if not spec["seeds"] or len(set(spec["seeds"])) != len(spec["seeds"]) or min(spec["seeds"]) < 0:
        raise ValueError("Invalid seed list")
    if spec["bootstrap_samples"] < 1:
        raise ValueError("Bootstrap sample count must be positive")
    output_root = (hgcn.ROOT / spec["output_root"]).resolve()
    if not output_root.is_relative_to(hgcn.HGCN_ROOT / "results"):
        raise ValueError("Private experiment outputs must stay under HGCN/results")
    cfg["study"].update(bands=spec["bands"], folds=spec["folds"], seeds=spec["seeds"])
    cfg["runtime"]["output_root"] = spec["output_root"]
    cfg["evaluation"].update(bootstrap_samples=spec["bootstrap_samples"], bootstrap_seed=spec["bootstrap_seed"])
    return spec, cfg, common


def assignments(man, spl, fold):
    """Keep the same canonical VCI patients; only add eligible training MCI rows."""
    original = hgcn.shared.fold_graphs(man, spl, fold)
    vci_rows = set(man.loc[man.cohort.eq("VCI"), "row"])
    vci_train = [r for r in original.train if r in vci_rows]
    val = [r for r in original.val if r in vci_rows]
    test = [r for r in original.test if r in vci_rows]
    result = {
        "vci_only": SimpleNamespace(train=vci_train, val=val, test=test),
        "vci_plus_mci": SimpleNamespace(train=list(original.train), val=val, test=test),
    }
    assert set(result["vci_plus_mci"].train) - set(vci_train) == set(original.train) - vci_rows
    assert set(result["vci_plus_mci"].train) & vci_rows == set(vci_train)
    for arm, selected in result.items():
        parts = {name: set(getattr(selected, name)) for name in ("train", "val", "test")}
        subjects = {name: set(man.loc[man.row.isin(rows), "subject_key"]) for name, rows in parts.items()}
        assert all(parts.values())
        assert subjects["train"].isdisjoint(subjects["val"] | subjects["test"])
        assert subjects["val"].isdisjoint(subjects["test"])
        assert not (parts["train"] | parts["val"] | parts["test"]) - set(original.train + original.val + original.test)
        assert not parts["train"] & set(original.val + original.test)
        if arm == "vci_only":
            assert parts["train"] <= vci_rows
    assert result["vci_only"].val == result["vci_plus_mci"].val
    assert result["vci_only"].test == result["vci_plus_mci"].test
    return result


def prepare(spec, cfg, common):
    hgcn.initialize(cfg, cfg["study"]["seeds"][0])
    prepared, rows, fingerprints = {}, [], []
    for band in spec["bands"]:
        adj, man, spl, graphs = hgcn.load_graphs(cfg, common, band)
        prepared[band] = adj, man, spl, graphs
        tested = []
        for fold in spec["folds"]:
            selected = assignments(man, spl, fold)
            tested.extend(selected["vci_only"].test)
            for arm, fg in selected.items():
                for partition in ("train", "val", "test"):
                    for row in getattr(fg, partition):
                        record = man.loc[row]
                        rows.append({"band": band, "fold": fold, "arm": arm, "partition": partition,
                                     "row": row, "subject_key": record.subject_key,
                                     "cohort": record.cohort, "site": record.site, "file": record.file})
                for partition, selected_rows in (("val", fg.val), ("test", fg.test)):
                    for row in selected_rows:
                        payload = b"".join(graphs[row][f"{partition}_{kind}"].numpy().tobytes() for kind in ("pos", "neg"))
                        fingerprints.append({"band": band, "fold": fold, "arm": arm, "partition": partition,
                                             "row": row, "pair_sha256": hashlib.sha256(payload).hexdigest()})
        assert sorted(tested) == sorted(man.loc[man.cohort.eq("VCI"), "row"].tolist())
        # One real gradient check on the allowed VCI training set, without an optimizer update.
        fold = spec["folds"][0]
        g = graphs[assignments(man, spl, fold)["vci_only"].train[0]]
        model = hgcn.HGCNModel(cfg, common["data"]["n_rois"])
        h = model.encode(g["features"], g["adj_train_norm"])
        loss = hgcn.make_loss(cfg["training"]["loss"], cfg["training"]["margin"])(
            model.decode(h, g["train_pos"]), model.decode(h, g["train_eval_neg"]))
        loss.backward()
        assert torch.isfinite(loss) and any(p.grad is not None for p in model.parameters())
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        print(f"{band}: fixed VCI assignments/pairs and a training gradient verified", flush=True)
    roles, pairs = pd.DataFrame(rows), pd.DataFrame(fingerprints)
    assert pairs.groupby(["band", "fold", "partition", "row"]).pair_sha256.nunique().eq(1).all()
    assert pairs.groupby(["band", "fold", "partition", "row"]).size().eq(2).all()
    return prepared, roles, pairs


def summarize(records, spec):
    summaries, differences = [], []
    for (band, seed), table in records.groupby(["band", "seed"], sort=False):
        rng = np.random.default_rng(spec["bootstrap_seed"])
        base = table[table.arm.eq("vci_only")].sort_values("row").set_index("row")
        on = table[table.arm.eq("vci_plus_mci")].set_index("row").loc[base.index]
        assert base.subject_key.equals(on.subject_key)
        masks = {"VCI": np.ones(len(base), bool)}
        masks.update({f"VCI_{site}": base.site.eq(site).to_numpy() for site in sorted(base.site.unique())})
        for subset, mask in masks.items():
            off, added = base.loc[mask], on.loc[mask]
            subjects = off.subject_key.to_numpy()
            idx, weights = hgcn.reference.make_resamples(subjects, spec["bootstrap_samples"], rng)
            delta = {"band": band, "seed": int(seed), "subset": subset, "comparison": "vci_plus_mci_minus_vci_only",
                     "n_graphs": len(off), "n_subjects": len(set(subjects))}
            for arm, values in (("vci_only", off), ("vci_plus_mci", added)):
                row = {"band": band, "seed": int(seed), "arm": arm, "subset": subset,
                       "n_graphs": len(values), "n_subjects": len(set(subjects)), "n_parameters": int(values.n_parameters.iloc[0])}
                for metric in ("roc_auc", "ap"):
                    v = values[metric].to_numpy()
                    row[metric] = float(v.mean())
                    row[f"{metric}_ci_lo"], row[f"{metric}_ci_hi"] = hgcn.reference.ci(hgcn.reference.boot_means(v, idx, None))
                    row[f"{metric}_subjectboot_ci_lo"], row[f"{metric}_subjectboot_ci_hi"] = hgcn.reference.ci(hgcn.reference.boot_means(v, None, weights))
                    row[f"{metric}_equal_patient_mean"] = float(values.groupby("subject_key")[metric].mean().mean())
                summaries.append(row)
            for metric in ("roc_auc", "ap"):
                d = added[metric].to_numpy() - off[metric].to_numpy()
                delta[f"diff_{metric}"] = float(d.mean())
                delta[f"diff_{metric}_ci_lo"], delta[f"diff_{metric}_ci_hi"] = hgcn.reference.ci(hgcn.reference.boot_means(d, idx, None))
                delta[f"diff_{metric}_subjectboot_ci_lo"], delta[f"diff_{metric}_subjectboot_ci_hi"] = hgcn.reference.ci(hgcn.reference.boot_means(d, None, weights))
            differences.append(delta)
    return pd.DataFrame(summaries), pd.DataFrame(differences)


def run_experiment(config_path=hgcn.HGCN_ROOT / "config/A1_02_mci_augmentation.yaml"):
    spec, cfg, common = read_config(config_path)
    prepared, roles, pairs = prepare(spec, cfg, common)
    output = hgcn.ROOT / spec["output_root"] / f"run_{uuid4().hex[:10]}"
    output.mkdir(parents=True)
    for name, value in (("augmentation.yaml", spec), ("hgcn_effective.yaml", cfg), ("shared_study_config.yaml", common)):
        (output / name).write_text(yaml.safe_dump(value, sort_keys=False))
    roles.to_csv(output / "recording_assignments.csv", index=False)
    pairs.to_csv(output / "evaluation_pair_fingerprints.csv", index=False)
    paths = [Path(__file__).resolve(), Path(config_path).resolve(), hgcn.HGCN_ROOT / "scripts/A1_01_link_prediction.py",
             hgcn.ROOT / spec["base_config"], hgcn.ROOT / cfg["study"]["shared_config"], hgcn.ROOT / "uv.lock"]
    paths += list(hgcn.UPSTREAM_ROOT.rglob("*.py"))
    paths += [hgcn.SHARED_ROOT / "src/fhnn_data.py", hgcn.SHARED_ROOT / "scripts/aim1_train_fold.py", hgcn.SHARED_ROOT / "scripts/aim1_eval.py"]
    paths += [p for p in hgcn.shared.INTERIM.iterdir() if p.is_file() and p.suffix in (".npy", ".csv", ".txt")]
    hashes = {str(p.relative_to(hgcn.ROOT)) if p.is_relative_to(hgcn.ROOT) else str(p): hgcn.sha256(p) for p in paths}
    provenance = {"sha256": hashes, "test_evaluated": False, "previously_viewed_test_cases": True,
                  "selection": "mean VCI-only validation graph ROC-AUC/AP", "purpose": "predeclared MCI training ablation; no hyperparameter search",
                  "uncertainty": "graph-weighted estimates with paired graph and subject-cluster bootstrap intervals",
                  "versions": {name: version(name) for name in ("torch", "numpy", "scipy", "pandas", "scikit-learn", "geoopt")}}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Augmentation run: {output}", flush=True)
    selected = []
    for band in spec["bands"]:
        _, man, spl, graphs = prepared[band]
        for seed in spec["seeds"]:
            for fold in spec["folds"]:
                for arm, fg in assignments(man, spl, fold).items():
                    folder = output / band.lower() / f"seed{seed}" / arm / f"fold{fold}"
                    print(f"Training {arm}: {band}, fold {fold}, {len(fg.train)} train / {len(fg.val)} VCI validation graphs", flush=True)
                    result = hgcn.train_fold(cfg, common, graphs, man, spl, band, fold, seed, folder, fold_assignment=fg)
                    result["arm"] = arm
                    (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
                    selected.append(result)
    (output / "selected_checkpoints.json").write_text(json.dumps(selected, indent=2) + "\n")
    print("All ablation checkpoints selected; now evaluating the fixed VCI test pairs.", flush=True)
    graph_records, pair_records = [], []
    for run in selected:
        band, seed, fold, arm = (run[k] for k in ("band", "seed", "fold", "arm"))
        _, man, spl, graphs = prepared[band]
        fg = assignments(man, spl, fold)[arm]
        folder = output / band.lower() / f"seed{seed}" / arm / f"fold{fold}"
        model = hgcn.HGCNModel(cfg, common["data"]["n_rois"])
        model.load_state_dict(torch.load(folder / "checkpoint.pt", weights_only=True, map_location="cpu"))
        model.eval()
        for row in fg.test:
            graph = graphs[row]
            with torch.no_grad():
                h = model.encode(graph["features"], graph["adj_train_norm"])
                pos, neg = (model.decode(h, graph[f"test_{key}"]).numpy() for key in ("pos", "neg"))
            auc, ap = hgcn.reference.graph_metrics(pos, neg)
            graph_records.append({"band": band, "seed": seed, "fold": fold, "arm": arm, "row": row,
                                  "subject_key": man.loc[row, "subject_key"], "site": man.loc[row, "site"],
                                  "roc_auc": auc, "ap": ap, "n_parameters": run["n_parameters"]})
            for label, key, scores in ((1, "pos", pos), (0, "neg", neg)):
                pair_records.extend({"band": band, "seed": seed, "fold": fold, "arm": arm, "row": row,
                                     "i": int(i), "j": int(j), "label": label, "score": float(score)}
                                    for (i, j), score in zip(graph[f"test_{key}"].numpy(), scores))
        assert hgcn.lorentz_error(model, [graphs[r] for r in fg.test]) <= 1e-3
        subset = pd.DataFrame([r for r in graph_records if (r["band"], r["seed"], r["fold"], r["arm"]) == (band, seed, fold, arm)])
        run["test"] = subset[["roc_auc", "ap"]].mean().to_dict()
        run["test_evaluated"] = True
        (folder / "metrics.json").write_text(json.dumps(run, indent=2) + "\n")
    records = pd.DataFrame(graph_records)
    assert not records.duplicated(["band", "seed", "arm", "row"]).any()
    assert records.groupby(["band", "seed", "arm"]).size().eq(int(man.cohort.eq("VCI").sum())).all()
    records.to_csv(output / "per_graph.csv", index=False)
    pd.DataFrame(pair_records).to_csv(output / "per_pair.csv", index=False)
    summary, differences = summarize(records, spec)
    summary.to_csv(output / "summary.csv", index=False)
    differences.to_csv(output / "paired_differences.csv", index=False)
    records.groupby(["band", "seed", "arm", "fold"])[["roc_auc", "ap"]].mean().reset_index().to_csv(output / "per_fold.csv", index=False)
    provenance.update(test_evaluated=True, training_seconds=sum(r["elapsed_seconds"] for r in selected))
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(summary[summary.subset.eq("VCI")][["band", "arm", "roc_auc", "ap"]].to_string(index=False), flush=True)
    print(differences[differences.subset.eq("VCI")].to_string(index=False), flush=True)
    print(f"Saved augmentation comparison: {output}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=hgcn.HGCN_ROOT / "config/A1_02_mci_augmentation.yaml")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        spec, cfg, common = read_config(args.config)
        prepare(spec, cfg, common)
    else:
        run_experiment(args.config)
