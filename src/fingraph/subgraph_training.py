"""Experiment 8, phase C2: run the baselines on labeled (positive / negative) groups of steps 1-41.

NEVER reads `proxy_targets_test.csv` or any label of steps >= 42. Evaluation sets:
  official_val   fit on the train groups (steps 1-34), score the validation groups (35-41)
  cv_fold1..3    forward-chaining by time: fit 1-10 -> test 11-20, fit 1-20 -> test 21-30, fit 1-30 -> test 31-41
  cv_pooled      the three out-of-time test blocks together (more positives, still never trained on the future)
S0 (mean of the 3 highest RATH logits) needs no training but its scores were fitted on steps <= 34, so it is
only unbiased on `official_val`; all other sets are flagged.
"""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .network_discovery import load_scores
from .subgraph_data import export_root
from .subgraph_features import NODE_FEATURES
from .subgraph_models import (MODEL_FEATURES, NN_PARAMS, NO_HISTORY_FEATURES, SEEDS, XGB_PARAMS, fit_predict_mlp,
                              fit_predict_sage, fit_predict_size, fit_predict_xgb)
from .subgraph_proxy import band_of

MODELS = ("size_control", "S0", "S1", "S1_no_history", "S2", "S3")
SEEDED = ("S1", "S1_no_history", "S2", "S3")           # the others are deterministic
FOLDS = {"cv_fold1": ((1, 10), (11, 20)), "cv_fold2": ((1, 20), (21, 30)), "cv_fold3": ((1, 30), (31, 41))}
MIN_TRAIN_PER_CLASS = 5


# ----------------------------------------------------------------------------- data

def top3_logit_mean(members: pd.DataFrame, scores: pd.DataFrame) -> pd.Series:
    """S0: mean of the 3 highest logits of the group's TX (every group has >= 3 TX)."""
    m = members.merge(scores[["tx_global", "logit"]], on="tx_global", how="left", validate="many_to_one")
    assert m.logit.notna().all(), "member TX without a score"
    m = m.sort_values(["network_id", "logit", "tx_global"], ascending=[True, False, True], kind="mergesort")
    return m.groupby("network_id").head(3).groupby("network_id").logit.mean().rename("s0")


def build_graph_store(nodes: pd.DataFrame, edges: pd.DataFrame, ids) -> dict:
    """network_id -> (raw node features, src, dst) with LOCAL node indices; groups without links get empty arrays."""
    nodes = nodes[nodes.network_id.isin(set(ids))].sort_values(["network_id", "tx_global"], kind="mergesort").reset_index(drop=True)
    nodes["local"] = nodes.groupby("network_id").cumcount()
    pos = pd.Series(nodes["local"].to_numpy(), index=nodes.tx_global.to_numpy())
    edges = edges[edges.network_id.isin(set(ids))].reset_index(drop=True)
    es = pos.reindex(edges.src_tx.to_numpy()).to_numpy().astype(np.int64)
    ed = pos.reindex(edges.dst_tx.to_numpy()).to_numpy().astype(np.int64)
    X = nodes[NODE_FEATURES].to_numpy(dtype=np.float32)
    e_idx = edges.groupby("network_id").indices
    empty = np.empty(0, dtype=np.int64)
    store = {}
    for gid, idx in nodes.groupby("network_id").indices.items():
        k = e_idx.get(gid)
        store[gid] = (X[idx], es[k] if k is not None else empty, ed[k] if k is not None else empty)
    return store


def load_labeled(drive_root, out_dir) -> pd.DataFrame:
    """Labeled groups of train and validation only (proxy positive / negative), with features and S0."""
    out_dir = Path(out_dir)
    gf = pd.read_csv(out_dir / "group_features.csv")
    tg = pd.concat([pd.read_csv(out_dir / "proxy_targets_train.csv"), pd.read_csv(out_dir / "proxy_targets_val.csv")])
    tg = tg[tg.proxy_y.notna()][["network_id", "proxy_y"]]
    D = gf.merge(tg, on="network_id", validate="one_to_one").rename(columns={"proxy_y": "y"})
    D["y"] = D["y"].astype(int)
    assert set(D.split) <= {"train", "val"} and D.step.max() <= 41, "only steps 1-41 may be used in phase C2"
    mem = pd.read_csv(out_dir / "members.csv")
    mem = mem[mem.network_id.isin(set(D.network_id))]
    D = D.merge(top3_logit_mean(mem, load_scores(export_root(drive_root), "RATH-Temporal")), on="network_id")
    return D.sort_values(["step", "network_id"]).reset_index(drop=True)


def eval_sets(D: pd.DataFrame):
    yield "official_val", D[D.split == "train"], D[D.split == "val"]
    for name, ((a, b), (c, d)) in FOLDS.items():
        yield name, D[D.step.between(a, b)], D[D.step.between(c, d)]


# ----------------------------------------------------------------------------- running models

def run_models(tr: pd.DataFrame, te: pd.DataFrame, store, models, seeds, log=None):
    """Returns (prediction rows, info rows) for one evaluation set."""
    rows, info = [], []
    for model in models:
        for seed in (seeds if model in SEEDED else (None,)):
            t0 = time.time()
            if model == "S0":
                score, meta = te["s0"].to_numpy(), {}
            elif model == "size_control":
                score, meta = fit_predict_size(tr, te, 42)
            elif model == "S1":
                score, meta = fit_predict_xgb(tr, te, seed)
            elif model == "S1_no_history":
                score, meta = fit_predict_xgb(tr, te, seed, NO_HISTORY_FEATURES)
            elif model == "S2":
                score, meta = fit_predict_mlp(tr, te, seed)
            elif model == "S3":
                score, meta = fit_predict_sage(tr, te, seed, store)
            else:
                raise ValueError(model)
            rows.append(pd.DataFrame({"model": model, "seed": -1 if seed is None else seed, "network_id": te.network_id.to_numpy(),
                                      "y": te.y.to_numpy(), "score": score}))
            info.append({"model": model, "seed": -1 if seed is None else seed, "seconds": round(time.time() - t0, 2), **meta})
            if log:
                log(f"  {model} seed={seed}: {round(time.time() - t0, 1)}s")
    return pd.concat(rows, ignore_index=True), pd.DataFrame(info)


def ensemble(preds: pd.DataFrame) -> pd.DataFrame:
    """Mean score over seeds per (eval_set, model, group)."""
    return preds.groupby(["eval_set", "model", "network_id"], as_index=False).agg(y=("y", "first"), score=("score", "mean"))


# ----------------------------------------------------------------------------- metrics

def _ap(y, s) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s)) if np.sum(y) > 0 else float("nan")


def _auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < np.sum(y) < len(y) else float("nan")


def bootstrap(y: np.ndarray, scores: dict, n_boot: int, seed: int = 0, ref: str = "size_control") -> dict:
    """Group bootstrap of AP per model and of the paired AP difference to `ref` (same resamples)."""
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(y), size=(n_boot, len(y)))
    ok = np.array([y[i].sum() > 0 for i in idx])
    ap = {m: np.array([_ap(y[i], s[i]) if o else np.nan for i, o in zip(idx, ok)]) for m, s in scores.items()}
    out = {}
    for m, a in ap.items():
        d = a - ap[ref] if ref in ap and m != ref else None
        q = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) if np.isfinite(v).any() else (np.nan, np.nan)
        out[m] = {"ap_lo": q(a)[0], "ap_hi": q(a)[1],
                  "delta_vs_ref_mean": float(np.nanmean(d)) if d is not None and np.isfinite(d).any() else np.nan,
                  "delta_lo": q(d)[0] if d is not None else np.nan, "delta_hi": q(d)[1] if d is not None else np.nan}
    return out


def metrics_tables(preds: pd.DataFrame, test_steps: dict, n_boot: int, seed: int = 0):
    """preds: per-seed predictions with an `eval_set` column. Returns (overall table, by-size-band table)."""
    ens = ensemble(preds)
    pooled = ens[ens.eval_set.isin(list(FOLDS))].assign(eval_set="cv_pooled")
    ens = pd.concat([ens, pooled], ignore_index=True)
    sizes = preds.drop_duplicates("network_id").set_index("network_id")["n_tx"] if "n_tx" in preds else None
    rows, band_rows = [], []
    for ev, d in ens.groupby("eval_set", sort=False):
        piv = d.pivot(index="network_id", columns="model", values="score")
        y = d.drop_duplicates("network_id").set_index("network_id").y.reindex(piv.index).to_numpy()
        boot = bootstrap(y, {m: piv[m].to_numpy() for m in piv.columns}, n_boot, seed)
        for m in piv.columns:
            s = piv[m].to_numpy()
            per_seed = preds[(preds.eval_set == ev) & (preds.model == m) & (preds.seed >= 0)] if ev != "cv_pooled" else preds.iloc[0:0]
            seed_ap = [_ap(g.y.to_numpy(), g.score.to_numpy()) for _, g in per_seed.groupby("seed")]
            biased = m == "S0" and ev != "official_val"
            rows.append({"eval_set": ev, "model": m, "n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum()),
                         "prevalence": float(y.mean()), "AP": _ap(y, s), "AUC": _auc(y, s), **boot[m],
                         "seed_AP_mean": float(np.mean(seed_ap)) if seed_ap else np.nan,
                         "seed_AP_sd": float(np.std(seed_ap)) if len(seed_ap) > 1 else np.nan,
                         "note": "S0 scores were fitted on steps <= 34 (in-sample)" if biased else ""})
            if sizes is not None:
                bands = pd.Series(piv.index.map(sizes)).map(band_of).to_numpy()
                for b in ("3-100", "101-500", "501+"):
                    k = bands == b
                    band_rows.append({"eval_set": ev, "model": m, "size_band": b, "n_pos": int(y[k].sum()),
                                      "n_neg": int(k.sum() - y[k].sum()), "AP": _ap(y[k], s[k]) if 0 < y[k].sum() < k.sum() else np.nan,
                                      "AUC": _auc(y[k], s[k])})
    return pd.DataFrame(rows), pd.DataFrame(band_rows)


# ----------------------------------------------------------------------------- orchestration

def run_phase_c2(drive_root, out_dir, models=MODELS, seeds=SEEDS, n_boot: int = 1000, log=print) -> dict:
    out_dir = Path(out_dir)
    D = load_labeled(drive_root, out_dir)
    nodes = pd.read_csv(out_dir / "node_features.csv")
    edges = pd.read_csv(out_dir / "group_tt_edges.csv")
    store = build_graph_store(nodes, edges, set(D.network_id)) if "S3" in models else None
    all_preds, all_info, counts = [], [], []
    for name, tr, te in eval_sets(D):
        c = {"eval_set": name, "train_groups": len(tr), "train_pos": int(tr.y.sum()), "train_neg": int((1 - tr.y).sum()),
             "test_groups": len(te), "test_pos": int(te.y.sum()), "test_neg": int((1 - te.y).sum()),
             "train_steps": f"{tr.step.min()}-{tr.step.max()}", "test_steps": f"{te.step.min()}-{te.step.max()}"}
        c["skipped"] = not (c["train_pos"] >= MIN_TRAIN_PER_CLASS and c["train_neg"] >= MIN_TRAIN_PER_CLASS
                            and c["test_pos"] >= 1 and c["test_neg"] >= 1)
        counts.append(c)
        if log:
            log(f"{name}: {c}")
        if c["skipped"]:
            continue
        preds, info = run_models(tr, te, store, models, seeds, log)
        all_preds.append(preds.assign(eval_set=name, n_tx=preds.network_id.map(te.set_index("network_id").n_tx)))
        all_info.append(info.assign(eval_set=name))
    preds = pd.concat(all_preds, ignore_index=True)
    info = pd.concat(all_info, ignore_index=True)
    metrics, by_band = metrics_tables(preds, {}, n_boot)
    for col in ("n_params", "epochs"):
        if col not in info:
            info[col] = np.nan
    model_info = info.groupby("model").agg(n_params=("n_params", "max"), seconds_total=("seconds", "sum"),
                                           epochs_mean=("epochs", "mean")).reset_index()
    cfg = {"models": list(models), "seeds": list(seeds), "model_features": MODEL_FEATURES,
           "no_history_features": NO_HISTORY_FEATURES, "node_features": NODE_FEATURES, "xgb": XGB_PARAMS, "nn": NN_PARAMS,
           "folds": {k: {"train": list(v[0]), "test": list(v[1])} for k, v in FOLDS.items()}, "n_boot": n_boot,
           "test_split_used": False, "step_is_input": False, "labels_as_input": False}
    try:
        import torch
        cfg["torch"], cfg["device"] = torch.__version__, str(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    except ImportError:
        pass
    tables = {"c2_data_counts.csv": pd.DataFrame(counts), "c2_metrics.csv": metrics, "c2_metrics_by_band.csv": by_band,
              "c2_model_info.csv": model_info, "c2_predictions.csv": preds}
    for fname, df in tables.items():
        df.to_csv(out_dir / fname, index=False)
    (out_dir / "c2_config.json").write_text(json.dumps(cfg, indent=2))
    z = out_dir / "phase08_C_baselines.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for n in ("c2_config.json", "c2_data_counts.csv", "c2_metrics.csv", "c2_metrics_by_band.csv", "c2_model_info.csv"):
            f.write(out_dir / n, n)
    return {"counts": tables["c2_data_counts.csv"], "metrics": metrics, "by_band": by_band, "model_info": model_info,
            "predictions": preds, "config": cfg, "zip": z}
