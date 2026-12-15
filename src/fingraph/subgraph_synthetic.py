"""Experiment 8, phase F: small controlled synthetic benchmark (separate from Elliptic++, no real labels).

Task A only: recognise the TYPE of a known directed motif inside a noisy candidate group.
  chain      v0 -> v1 -> ... -> v(n-1)
  fan_in     many -> one sink
  fan_out    one source -> many
  diamond    one source -> many middle nodes -> one sink (branch and merge)
Every group is a DAG (ranks decide edge direction, so there is never a TX cycle - unlike the Experiment 7
generator, which also symmetrised the links). Noise = extra TX attached to the motif, random extra internal links
and dropped motif links, i.e. a blurred group boundary. Class balance and size distribution are identical for all
classes, so size alone cannot solve the task. Generator seeds differ per split; the large-size test uses sizes
never seen in training. This shows what the models CAN recognise in a controlled setting; it says nothing about
real laundering patterns. Task B (boundary reconstruction) and embedding retrieval are not part of this benchmark.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .subgraph_features import NODE_FEATURES, step_features
from .subgraph_models import (NN_PARAMS, SEEDS, XGB_PARAMS, GraphData, apply_standardizer, fit_standardizer, get_device,
                              make_sage, _torch)
from .subgraph_training import build_graph_store

CLASSES = ("chain", "fan_in", "fan_out", "diamond")
NOISE_LEVELS = (0.0, 0.3, 0.6)
SIZES = {"train": (6, 20), "val": (6, 20), "test": (6, 20), "test_large": (21, 40)}
SEED_OF_SPLIT = {"train": 1000, "val": 2000, "test": 3000, "test_large": 4000}   # separate generator seeds
N_PER_CLASS = {"train": 400, "val": 100, "test": 100, "test_large": 100}
DIRECTED_FEATURES = ["n_tx", "n_tt_internal", "internal_edge_share", "tt_density", "tt_mean_deg", "in_deg_max",
                     "out_deg_max", "in_deg_std", "out_deg_std", "share_branch", "share_merge", "share_isolated",
                     "n_components", "largest_comp_share"]
UNDIRECTED_FEATURES = ["n_tx", "n_tt_internal", "internal_edge_share", "tt_density", "tt_mean_deg", "share_isolated",
                       "n_components", "largest_comp_share"]           # nothing that depends on link direction
SIZE_PAIR = ["n_tx", "n_tt_internal"]
SYN_NN = dict(max_epochs=100, patience=15, batch=32, lr=1e-3, weight_decay=1e-4)


# ----------------------------------------------------------------------------- generator

def motif_edges(kind: str, n: int) -> list:
    if kind == "chain":
        return [(i, i + 1) for i in range(n - 1)]
    if kind == "fan_in":
        return [(i, n - 1) for i in range(n - 1)]
    if kind == "fan_out":
        return [(0, i) for i in range(1, n)]
    if kind == "diamond":
        return [(0, i) for i in range(1, n - 1)] + [(i, n - 1) for i in range(1, n - 1)]
    raise ValueError(kind)


def make_group(rng, kind: str, n: int, noise: float, drop: float = 0.1, extra: float = 0.1):
    """Returns (edges as (src, dst) over nodes 0..N-1, N). Edges always point from lower to higher rank -> DAG."""
    motif = motif_edges(kind, n)
    kept = [e for e in motif if rng.rand() >= drop] or [motif[0]]
    k = int(round(noise * n))
    N = n + k
    rank = np.concatenate([np.arange(n, dtype=float), rng.uniform(-1.0, n, k)])      # motif edges already go low -> high
    pairs = [(j, int(rng.randint(0, N))) for j in range(n, N) for _ in range(int(rng.randint(1, 3)))]
    pairs += [(int(rng.randint(0, N)), int(rng.randint(0, N))) for _ in range(int(round(extra * n)))]
    edges = set(kept)
    for u, v in pairs:
        if u != v:
            edges.add((u, v) if rank[u] < rank[v] else (v, u))
    return sorted(edges), N


def make_dataset(split: str, n_per_class: int | None = None, seed: int | None = None):
    """All groups of a split inside ONE synthetic step graph (local index = global TX id)."""
    rng = np.random.RandomState(SEED_OF_SPLIT[split] if seed is None else seed)
    lo, hi = SIZES[split]
    n_per_class = N_PER_CLASS[split] if n_per_class is None else n_per_class
    meta, mem, src, dst, tx = [], [], [], [], 0
    for c, kind in enumerate(CLASSES):
        for i in range(n_per_class):
            n, noise = int(rng.randint(lo, hi + 1)), NOISE_LEVELS[int(rng.randint(len(NOISE_LEVELS)))]
            edges, N = make_group(rng, kind, n, noise)
            ids = tx + rng.permutation(N)                                            # no information in the node order
            gid = f"{split}_{c}_{i}"
            meta.append({"network_id": gid, "y": c, "kind": kind, "n_motif": n, "noise": noise})
            mem += [{"network_id": gid, "step": 1, "tx_global": int(t)} for t in ids]
            src += [int(ids[u]) for u, _ in edges]
            dst += [int(ids[v]) for _, v in edges]
            tx += N
    return {"meta": pd.DataFrame(meta), "mem": pd.DataFrame(mem), "tt": np.array([src, dst], dtype=np.int64), "n_tx": tx}


def featurize(ds: dict):
    """Same feature code as Elliptic++ (step_features); no addresses exist in this benchmark."""
    z = np.empty((2, 0), dtype=np.int64)
    g, nodes, edges = step_features(np.arange(ds["n_tx"]), np.empty(0, dtype=np.int64), ds["tt"], z, z, ds["mem"], 1,
                                    np.empty(0, dtype=bool))
    return g.merge(ds["meta"], on="network_id", validate="one_to_one"), nodes, edges


# ----------------------------------------------------------------------------- models

def _fit_xgb(train, cols, seed):
    from xgboost import XGBClassifier
    p = {**XGB_PARAMS, "eval_metric": "mlogloss", "objective": "multi:softprob"}
    return XGBClassifier(**p, random_state=seed).fit(train[cols].to_numpy(float), train["y"])


def predict_size_control(train, tests: dict) -> dict:
    from sklearn.linear_model import LogisticRegression
    mu, sd = fit_standardizer(train[["n_tx"]].to_numpy())
    clf = LogisticRegression(max_iter=1000).fit(apply_standardizer(train[["n_tx"]].to_numpy(), mu, sd), train["y"])
    return {k: clf.predict_proba(apply_standardizer(v[["n_tx"]].to_numpy(), mu, sd)) for k, v in tests.items()}


def predict_xgb(train, tests: dict, cols, seed) -> dict:
    clf = _fit_xgb(train, cols, seed)
    return {k: clf.predict_proba(v[cols].to_numpy(float)) for k, v in tests.items()}


def predict_sage(feats: dict, stores: dict, seed: int, eval_names, p=SYN_NN) -> dict:
    """Direction-aware GraphSAGE (4 outputs). Early stopping on validation accuracy."""
    torch = _torch()
    dev = get_device()
    tr = feats["train"]
    mu, sd = fit_standardizer(np.concatenate([stores["train"][g][0] for g in tr.network_id]))
    smu, ssd = fit_standardizer(tr[SIZE_PAIR].to_numpy())

    def data(name):
        df = feats[name]
        graphs = [(apply_standardizer(stores[name][g][0], mu, sd).astype(np.float32), stores[name][g][1], stores[name][g][2])
                  for g in df.network_id]
        return GraphData(graphs, apply_standardizer(df[SIZE_PAIR].to_numpy(), smu, ssd), dev)

    def logits(model, d, chunk=100):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(d.batch(np.arange(i, min(i + chunk, d.n)))) for i in range(0, d.n, chunk)]).softmax(1).cpu().numpy()

    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    model = make_sage(len(NODE_FEATURES), NN_PARAMS["hidden"], NN_PARAMS["dropout"], n_out=len(CLASSES)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    d_tr, d_va = data("train"), data("val")
    y_tr = torch.tensor(tr["y"].to_numpy(), dtype=torch.long, device=dev)
    y_va = feats["val"]["y"].to_numpy()
    best, best_acc, bad = None, -1.0, 0
    for _ in range(p["max_epochs"]):
        model.train()
        perm = rng.permutation(d_tr.n)
        for i in range(0, len(perm), p["batch"]):
            b = perm[i:i + p["batch"]]
            opt.zero_grad()
            torch.nn.functional.cross_entropy(model(d_tr.batch(b)), y_tr[torch.as_tensor(b, device=dev)]).backward()
            opt.step()
        acc = float((logits(model, d_va).argmax(1) == y_va).mean())
        if acc > best_acc + 1e-9:
            best_acc, bad = acc, 0
            best = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= p["patience"]:
                break
    model.load_state_dict(best)
    return {name: logits(model, data(name)) for name in eval_names}


# ----------------------------------------------------------------------------- evaluation

def score_table(probs: dict, feats: dict, per_seed: dict):
    from sklearn.metrics import confusion_matrix, f1_score
    rows, cms = [], []
    for model, by_split in probs.items():
        for split, P in by_split.items():
            df = feats[split]
            y, pred = df["y"].to_numpy(), P.argmax(1)
            for noise in ("all", *NOISE_LEVELS):
                m = np.ones(len(y), bool) if noise == "all" else (df["noise"].to_numpy() == noise)
                accs = per_seed.get((model, split), [])
                rows.append({"split": split, "noise": str(noise), "model": model, "n": int(m.sum()),
                             "accuracy": float((pred[m] == y[m]).mean()),
                             "macro_f1": float(f1_score(y[m], pred[m], average="macro", labels=list(range(len(CLASSES))))),
                             "seed_acc_sd": float(np.std(accs)) if len(accs) > 1 and noise == "all" else np.nan})
            if split.startswith("test"):
                cm = confusion_matrix(y, pred, labels=list(range(len(CLASSES))))
                cms.append(pd.DataFrame(cm, index=[f"true_{c}" for c in CLASSES], columns=[f"pred_{c}" for c in CLASSES])
                           .assign(model=model, split=split).reset_index().rename(columns={"index": "true"}))
    return pd.DataFrame(rows), pd.concat(cms, ignore_index=True)


def run_phase_f(out_dir, seeds=SEEDS, n_per_class: dict | None = None, log=print) -> dict:
    out_dir = Path(out_dir) / "F_synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)
    sizes = {**N_PER_CLASS, **(n_per_class or {})}
    feats, stores = {}, {}
    for split in SIZES:
        g, nodes, edges = featurize(make_dataset(split, sizes[split]))
        feats[split], stores[split] = g, build_graph_store(nodes, edges, set(g.network_id))
    tests = {k: feats[k] for k in ("val", "test", "test_large")}
    probs = {"size_control": predict_size_control(feats["train"], tests)}
    per_seed = {}
    for name, cols in (("S1", DIRECTED_FEATURES), ("S1_undirected", UNDIRECTED_FEATURES)):
        runs = [predict_xgb(feats["train"], tests, cols, s) for s in seeds]
        probs[name] = {k: np.mean([r[k] for r in runs], axis=0) for k in tests}
        for k in tests:
            per_seed[(name, k)] = [float((r[k].argmax(1) == feats[k]["y"].to_numpy()).mean()) for r in runs]
    runs = []
    for s in seeds:
        runs.append(predict_sage(feats, stores, s, list(tests)))
        if log:
            log(f"S3 seed {s} done")
    probs["S3"] = {k: np.mean([r[k] for r in runs], axis=0) for k in tests}
    for k in tests:
        per_seed[("S3", k)] = [float((r[k].argmax(1) == feats[k]["y"].to_numpy()).mean()) for r in runs]
    metrics, confusion = score_table(probs, feats, per_seed)
    cfg = {"classes": list(CLASSES), "noise_levels": list(NOISE_LEVELS), "sizes": SIZES, "n_per_class": sizes,
           "generator_seeds": SEED_OF_SPLIT, "model_seeds": list(seeds), "directed_features": DIRECTED_FEATURES,
           "undirected_features": UNDIRECTED_FEATURES, "chance_accuracy": 1 / len(CLASSES), "tx_cycles": False,
           "task_a_only": True, "real_labels_used": False}
    (out_dir / "synthetic_config.json").write_text(json.dumps(cfg, indent=2))
    metrics.to_csv(out_dir / "synthetic_metrics.csv", index=False)
    confusion.to_csv(out_dir / "synthetic_confusion.csv", index=False)
    z = out_dir / "phase08_F_synthetic.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for n in ("synthetic_config.json", "synthetic_metrics.csv", "synthetic_confusion.csv"):
            f.write(out_dir / n, n)
    return {"metrics": metrics, "confusion": confusion, "config": cfg, "zip": z}
