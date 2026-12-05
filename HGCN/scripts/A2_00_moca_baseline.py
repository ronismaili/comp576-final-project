"""Initial HGCN Aim 2: full-graph features and the four pre-specified classifiers.

Run from the repository root: uv run python HGCN/scripts/A2_00_moca_baseline.py [--check]
Use --permutations 1000 for the planned final permutation budget. Default 20 is a
clearly labelled pilot. Source encoders and all shared files are read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
import yaml
from threadpoolctl import threadpool_limits

import A1_01_link_prediction as hgcn
import aim2_classify as classifiers
from aim2_embed import full_graph_input

ROOT = hgcn.ROOT
ARM = hgcn.HGCN_ROOT


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_config(path=ARM / "config/A2_00_moca_baseline.yaml"):
    cfg = yaml.safe_load(Path(path).read_text())
    if not cfg["bands"] or len(set(cfg["bands"])) != len(cfg["bands"]) or not set(cfg["bands"]) <= {"Alpha", "Theta"}:
        raise ValueError("Choose distinct Alpha/Theta bands from the saved encoder run")
    if set(cfg["models"]) != {"M1", "M2", "M3", "M4"} or len(cfg["models"]) != 4:
        raise ValueError("This pre-specified suite requires the four models M1–M4")
    if cfg["primary"] not in cfg["models"] or cfg["n_permutations"] < 0 or cfg["threads"] < 1:
        raise ValueError("Invalid primary model, permutation budget, or thread count")
    if not (ROOT / cfg["output_root"]).resolve().is_relative_to(ARM / "results"):
        raise ValueError("Patient-level outputs must stay in ignored HGCN/results")
    run = ROOT / cfg["source_run"]
    enc = yaml.safe_load((run / "hgcn.yaml").read_text())
    common = yaml.safe_load((run / "shared_study_config.yaml").read_text())
    if enc["model"]["curvature"] != -1 or enc["model"]["intrinsic_dim"] != 2:
        raise ValueError("Current feature implementation expects the saved curvature -1, intrinsic-dim 2 encoders")
    if set(enc["study"]["folds"]) != set(range(1, common["splits"]["n_folds"] + 1)):
        raise ValueError("All outer-fold encoders are required")
    provenance = json.loads((run / "provenance.json").read_text())
    for rel in ["VCI_FHNN/data/interim/manifest.csv", "VCI_FHNN/data/interim/splits.csv",
                "VCI_FHNN/config/study_config.yaml"]:
        if digest(ROOT / rel) != provenance["sha256"][rel]:
            raise ValueError("Shared patient assignments or study configuration differ from the encoder run")
    return cfg, enc, common


def population(cfg, man, spl):
    # The prepared label table contains one row per subject and separate visit columns.
    labels = pd.read_csv(ROOT / cfg["labels"], usecols=["subject_key", "moca_1m"])
    if labels.subject_key.duplicated().any():
        raise ValueError("Label table must have one row per subject")
    subjects = spl.loc[spl.in_aim2.eq(1), ["subject_key", "site", "fold"]]
    first = man.loc[man.cohort.eq("VCI") & man.session.eq(1), ["subject_key", "row"]]
    people = (subjects.merge(first, on="subject_key", how="left", validate="one_to_one")
              .merge(labels, on="subject_key", how="left", validate="one_to_one")
              .sort_values(["site", "subject_key"]).reset_index(drop=True))
    if people[["row", "moca_1m"]].isna().any().any() or not people.subject_key.is_unique:
        raise ValueError("An eligible subject lacks a unique visit-1 recording or one-month MoCA")
    if not people.moca_1m.between(0, 30).all():
        raise ValueError("Invalid one-month MoCA range")
    people["row"] = people["row"].astype(int)
    people["impaired"] = people.moca_1m.lt(26).astype(int)
    if (len(people), int(people.impaired.eq(0).sum()), int(people.impaired.sum())) != (
            cfg["expected_subjects"], cfg["expected_normal"], cfg["expected_impaired"]):
        raise ValueError("Eligible population/class counts differ from the agreed primary task")
    return people


def geometry_features(z):
    """Exact curvature -1 radii, tangent vectors and summed regional geodesic distances.

    No HGCN sqdist call: that decoder helper clips squared distances to 50.
    """
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 3 or z.shape[-1] != 3 or not np.isfinite(z).all():
        raise ValueError("Expected finite subject x region x 3 hyperboloid points")
    q = -(z[..., 0] ** 2) + (z[..., 1:] ** 2).sum(-1)
    error = float(np.abs(q + 1).max())
    if error > 1e-3 or (z[..., 0] <= 0).any():
        raise ValueError("Invalid upper-sheet hyperboloid embeddings")
    radius = np.arccosh(np.maximum(z[..., 0], 1.0))
    spatial = z[..., 1:]
    norm = np.linalg.norm(spatial, axis=-1)
    scale = np.divide(radius, norm, out=np.zeros_like(radius), where=norm > 0)
    tangent = (spatial * scale[..., None]).reshape(len(z), -1)
    minus_inner = z[:, None, :, 0] * z[None, :, :, 0] - np.einsum("ird,jrd->ijr", spatial, spatial)
    distances = np.arccosh(np.maximum(minus_inner, 1.0)).sum(-1)
    distances = (distances + distances.T) / 2
    np.fill_diagonal(distances, 0.0)
    if not all(np.isfinite(x).all() for x in (radius, tangent, distances)):
        raise FloatingPointError("Non-finite geometric features")
    assert np.allclose(np.linalg.norm(tangent.reshape(z.shape[0], z.shape[1], 2), axis=-1), radius)
    assert np.allclose(distances, distances.T) and not np.diag(distances).any()
    return {"radii": radius, "tangent": tangent, "D": distances}, error


def extract_features(cfg, enc, common, band):
    hgcn.initialize(enc, cfg["encoder_seed"])
    adj, man, spl = hgcn.shared.load_dataset(common, band)
    original = json.loads((ROOT / cfg["source_run"] / "provenance.json").read_text())
    rel = f"VCI_FHNN/data/interim/adj_top5_{band.lower()}.npy"
    if digest(ROOT / rel) != original["sha256"][rel]:
        raise ValueError("Prepared graphs differ from the source encoder run")
    people = population(cfg, man, spl)
    dtype = getattr(torch, enc["runtime"]["dtype"])
    inputs = []
    for row in people.row:
        if int(np.triu(adj[row], 1).sum()) != 200:
            raise ValueError("Aim 2 requires each full 200-edge graph")
        f, a = full_graph_input(adj[row])
        f, a = f.to(dtype), a.to(dtype).coalesce()
        assert int((a.to_dense() > 0).sum()) == 490  # 400 off-diagonal entries + 90 self loops.
        inputs.append((f, a))
    feats, embeddings, reports, in_train, in_val = {}, [], [], [], []
    for fold in range(1, common["splits"]["n_folds"] + 1):
        fg = hgcn.shared.fold_graphs(man, spl, fold)
        test_keys = set(people.loc[people.fold.eq(fold), "subject_key"])
        seen = set(man.loc[man.row.isin(fg.train + fg.val), "subject_key"])
        if test_keys & seen:
            raise ValueError("An Aim 2 evaluation patient was seen during encoder fitting or validation")
        folder = ROOT / cfg["source_run"] / band.lower() / f"seed{cfg['encoder_seed']}" / f"fold{fold}"
        model = hgcn.HGCNModel(enc, common["data"]["n_rois"])
        model.load_state_dict(torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True))
        model.eval()
        with torch.no_grad():
            z = torch.stack([model.encode(f, a) for f, a in inputs]).numpy()
        features, error = geometry_features(z)
        # Independently check the analytic tangent formula against the encoder manifold.
        direct = model.encoder.manifold.logmap0(torch.from_numpy(z.reshape(-1, 3)), model.c).numpy()
        assert np.allclose(features["tangent"], direct[:, 1:].reshape(len(people), -1), rtol=1e-7, atol=1e-8)
        feats[fold] = features
        embeddings.append(z)
        train_mask = people.row.isin(fg.train).to_numpy()
        val_mask = people.row.isin(fg.val).to_numpy()
        in_train.append(train_mask)
        in_val.append(val_mask)
        reports.append({"fold": fold, "constraint_max_error": error,
                        "n_classifier_test": int(people.fold.eq(fold).sum()),
                        "n_in_encoder_train": int(train_mask.sum()), "n_in_encoder_val": int(val_mask.sum()),
                        "radius_mean": float(features["radii"].mean()),
                        "radius_min": float(features["radii"].min()), "radius_max": float(features["radii"].max())})
    return people, feats, np.stack(embeddings), np.array(in_train), np.array(in_val), reports


def run_experiment(config_path=ARM / "config/A2_00_moca_baseline.yaml", permutations=None, check_only=False):
    cfg, enc, common = read_config(config_path)
    if permutations is not None:
        if permutations < 0:
            raise ValueError("Permutation count cannot be negative")
        cfg["n_permutations"] = permutations
    if check_only:
        for band in cfg["bands"]:
            people, _, z, _, _, _ = extract_features(cfg, enc, common, band)
            print(f"{band}: {len(people)} eligible patients, full graphs, five encoders and geometric features checked", flush=True)
        return None
    out = ROOT / cfg["output_root"] / f"run_{uuid4().hex[:10]}"
    out.mkdir(parents=True)
    (out / "aim2.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / "encoder_config.yaml").write_text(yaml.safe_dump(enc, sort_keys=False))
    paths = [Path(__file__).resolve(), ROOT / "HGCN/scripts/A1_01_link_prediction.py", Path(config_path).resolve(),
             ROOT / cfg["labels"], hgcn.SHARED_ROOT / "scripts/aim2_classify.py",
             hgcn.SHARED_ROOT / "scripts/aim2_embed.py", hgcn.SHARED_ROOT / "src/fhnn_data.py",
             ROOT / "uv.lock", ROOT / cfg["source_run"] / "hgcn.yaml"]
    paths += [p for p in hgcn.shared.INTERIM.iterdir() if p.suffix in (".csv", ".npy", ".txt")]
    paths += list((ROOT / cfg["source_run"]).glob("*/seed0/fold*/checkpoint.pt"))
    provenance = {"task": "one_month_binary_moca", "source_run": cfg["source_run"],
                  "source_hashes": {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): digest(p) for p in paths},
                  "label_use": "classifier targets only; encoders are frozen and label-free",
                  "status": "running", "actual_permutations": cfg["n_permutations"],
                  "final_permutation_target": cfg["final_permutation_target"],
                  "inference_stage": "pilot" if cfg["n_permutations"] < cfg["final_permutation_target"] else "planned_budget",
                  "classifier_protocol": "Yash's pre-specified M1-M4 helpers; inner 3-fold selection, outer-fold predictions"}
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    all_rows, all_confusion, start = [], [], time.perf_counter()
    prepared = []
    with threadpool_limits(limits=cfg["threads"]):
        for band in cfg["bands"]:
            people, features, z, in_train, in_val, reports = extract_features(cfg, enc, common, band)
            y, folds, sites = people.impaired.to_numpy(), people.fold.to_numpy(), people.site.to_numpy()
            folder = out / band.lower()
            folder.mkdir()
            np.savez_compressed(folder / "features.npz", subject_key=people.subject_key.to_numpy(dtype=str),
                                row=people.row.to_numpy(), site=sites.astype(str), fold=folds,
                                in_encoder_train=in_train, in_encoder_validation=in_val, Z=z,
                                radii=np.stack([features[k]["radii"] for k in sorted(features)]),
                                tangent=np.stack([features[k]["tangent"] for k in sorted(features)]),
                                D=np.stack([features[k]["D"] for k in sorted(features)]))
            profiles = np.stack([features[k]["radii"].mean(0) for k in sorted(features)])
            cc = np.corrcoef(profiles)
            (folder / "feature_summary.json").write_text(json.dumps({"n_subjects": len(people),
                "n_normal": int((y == 0).sum()), "n_impaired": int(y.sum()), "folds": reports,
                "radius_profile_correlation_between_encoders": cc.tolist()}, indent=2) + "\n")
            predictions = people[["subject_key", "site", "fold"]].copy()
            predictions["true_impaired"] = y
            observed = []
            print(f"{band}: features saved for {len(people)} patients (normal {int((y==0).sum())}, impaired {int(y.sum())})", flush=True)
            for model in cfg["models"]:
                p, scores = classifiers.run_cv(model, "current", features, folds, y)
                p = p.astype(int)
                row = {"band": band, "model": model, "primary": model == cfg["primary"],
                       **classifiers.class_metrics(y, p, folds, sites), **classifiers.auc_metrics(y, scores)}
                observed.append(row)
                predictions[f"prediction_{model}"], predictions[f"score_{model}"] = p, scores
                all_confusion.append({"band": band, "model": model, **{k: row[k] for k in ("tn", "fp", "fn", "tp")}})
                print(f"{band} {model}: BA {row['balanced_accuracy']:.3f}, macro-F1 {row['macro_f1']:.3f}, AUC {row['auc']:.3f}", flush=True)
            predictions.to_csv(folder / "predictions.csv", index=False)
            pd.DataFrame(observed).to_csv(folder / "observed_summary.csv", index=False)
            prepared.append((band, features, folds, y, sites, folder, observed))
            all_rows.extend(observed)
            pd.DataFrame(all_rows).to_csv(out / "observed_summary.csv", index=False)
        # Finish and persist both bands' observed results before permutation work.
        print("All observed classifications saved; starting the configured permutation budget.", flush=True)
        for band, features, folds, y, sites, folder, observed in prepared:
            # Observed predictions are persisted before potentially lengthy permutations.
            null = []
            pstart = time.perf_counter()
            for i in range(cfg["n_permutations"]):
                null.append(classifiers.perm_once(cfg["permutation_seed"] + i, cfg["models"], "current",
                                                  features, folds, y, sites, y))
                if i == 0 or (i + 1) % 10 == 0:
                    print(f"{band}: permutation {i+1}/{cfg['n_permutations']} ({time.perf_counter()-pstart:.1f}s)", flush=True)
            nd = pd.DataFrame(null)
            if len(nd):
                nd.to_csv(folder / "permutation_null.csv", index=False)
            for row in observed:
                m = row["model"]
                row["n_permutations"] = len(nd)
                row["inference_stage"] = provenance["inference_stage"]
                row["perm_p"] = float((1 + (nd[m] >= row["balanced_accuracy"]).sum()) / (1 + len(nd))) if len(nd) else np.nan
                row["null_ba_mean"] = float(nd[m].mean()) if len(nd) else np.nan
            corrected = classifiers.holm([r["perm_p"] for r in observed]) if len(nd) else [np.nan] * len(observed)
            for row, p in zip(observed, corrected):
                row["holm_p"] = p
            pd.DataFrame(observed).to_csv(folder / "summary.csv", index=False)
            pd.DataFrame(all_rows).to_csv(out / "summary.csv", index=False)
            print(f"{band}: observed evaluation and {len(nd)}-permutation {provenance['inference_stage']} complete", flush=True)
    pd.DataFrame(all_confusion).to_csv(out / "confusion.csv", index=False)
    provenance.update(status="complete", elapsed_seconds=time.perf_counter()-start,
                      completed_bands=cfg["bands"], n_subjects=cfg["expected_subjects"],
                      final_permutation_budget_complete=cfg["n_permutations"] >= cfg["final_permutation_target"])
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(pd.DataFrame(all_rows)[["band", "model", "balanced_accuracy", "macro_f1", "auc", "perm_p", "holm_p", "inference_stage"]].to_string(index=False), flush=True)
    print(f"Saved Aim 2 run: {out}", flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ARM / "config/A2_00_moca_baseline.yaml")
    p.add_argument("--permutations", type=int)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run_experiment(args.config, args.permutations, args.check)
