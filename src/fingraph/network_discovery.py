"""Experiment 7, phase B: score-only and Leiden baselines under a review budget.

Nothing in this module reads labels. Rankings use the logit (not the saturated sigmoid score);
ties are broken by `tx_global`, so every ranking is deterministic.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


# ----------------------------------------------------------------------------- scores / budget

def load_scores(root, model: str) -> pd.DataFrame:
    """tx_global, step, logit for one model (all 49 steps)."""
    d = pd.read_csv(Path(root) / model / "all_scores.csv", usecols=["tx_global", "step", "logit"])
    return d.astype({"tx_global": "int64", "step": "int64", "logit": "float64"})


def rank_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Highest logit first; ties by smaller tx_global."""
    return df.sort_values(["logit", "tx_global"], ascending=[False, True], kind="mergesort")


def allocate_budget(sizes: dict, B: int, min_per_step: int = 5) -> dict:
    """Split a total budget B over steps: a minimum per step, the rest proportional to step size
    (largest-remainder rounding, ties to the earlier step). Sums to B unless steps are too small."""
    steps = sorted(sizes)
    base = min(min_per_step, B // len(steps))
    alloc = {t: min(base, sizes[t]) for t in steps}
    rest = B - sum(alloc.values())
    total = sum(sizes[t] for t in steps)
    raw = {t: rest * sizes[t] / total for t in steps}
    extra = {t: int(np.floor(raw[t])) for t in steps}
    left = rest - sum(extra.values())
    for t in sorted(steps, key=lambda t: (-(raw[t] - extra[t]), t))[:left]:
        extra[t] += 1
    return {t: min(alloc[t] + extra[t], sizes[t]) for t in steps}


def step_budgets(scores: pd.DataFrame, steps, B: int, min_per_step: int = 5) -> dict:
    sizes = scores[scores.step.isin(list(steps))].groupby("step").size().to_dict()
    return allocate_budget(sizes, B, min_per_step)


# ----------------------------------------------------------------------------- score-only

def score_only_global(scores: pd.DataFrame, steps, B: int) -> pd.DataFrame:
    """One pool: top-B transactions over all given steps."""
    d = rank_transactions(scores[scores.step.isin(list(steps))]).head(B)
    out = d[["tx_global", "step"]].copy()
    out["target_step"] = out["step"]
    out["rank"] = np.arange(1, len(out) + 1)
    return out.reset_index(drop=True)


def score_only_per_step(scores: pd.DataFrame, steps, alloc: dict) -> pd.DataFrame:
    """Per-step budgets: top-alloc[t] transactions within each step t."""
    parts = []
    for t in sorted(steps):
        d = rank_transactions(scores[scores.step == t]).head(alloc[t])
        o = d[["tx_global", "step"]].copy()
        o["target_step"] = t
        o["rank"] = np.arange(1, len(o) + 1)
        parts.append(o)
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------- Leiden baseline

def step_projection(root, step: int, hub_cap: int = 30) -> dict:
    """Undirected weighted TX graph for ONE step (direction and input/output role are dropped).

    Edges: direct TX-TX links (weight 1) plus shared-address links. An address touching d
    transactions links each pair with weight 1/(d-1); addresses with d > hub_cap (hubs) or d < 2
    are skipped, so no dense pair explosion is ever materialised.
    """
    with np.load(Path(root) / "graph" / f"step_{step:02d}.npz", allow_pickle=False) as g:
        tx, n_addr = g["tx_global"], len(g["addr_global"])
        tt, inp, out = g["tt"], g["inp"], g["out"]
    n = len(tx)
    # (address, tx) incidences; the same address can be input and output of one TX -> count once
    inc = np.stack([np.concatenate([inp[0], out[1]]), np.concatenate([inp[1], out[0]])], 1)
    if len(inc):
        inc = np.unique(inc, axis=0)
    deg = np.bincount(inc[:, 0], minlength=n_addr)
    keep = (deg >= 2) & (deg <= hub_cap)
    skipped = int((deg > hub_cap).sum())
    inc = inc[keep[inc[:, 0]]]
    w = 1.0 / np.maximum(deg - 1, 1)
    shape = (n, max(n_addr, 1))  # some scipy versions reject zero-width matrices
    M = sparse.csr_matrix((np.ones(len(inc)), (inc[:, 1], inc[:, 0])), shape=shape)
    Mw = sparse.csr_matrix((w[inc[:, 0]], (inc[:, 1], inc[:, 0])), shape=shape)
    P = Mw @ M.T
    T = sparse.csr_matrix((np.ones(tt.shape[1]), (tt[0], tt[1])), shape=(n, n))
    T = ((T + T.T) > 0).astype(float)
    W = sparse.triu(P + T, k=1).tocoo()
    return {"tx": tx, "rows": W.row, "cols": W.col, "w": W.data,
            "stats": {"step": step, "n_tx": n, "n_edges": int(W.nnz), "hub_addresses_skipped": skipped}}


def leiden_membership(n: int, rows, cols, w, resolution: float = 1.0, seed: int = 42) -> np.ndarray:
    """Leiden (modularity) membership for an undirected weighted edge list over n nodes."""
    if len(w) == 0:
        return np.arange(n)  # no edges: every node is its own community
    import igraph as ig
    g = ig.Graph(n=n, edges=list(zip(np.asarray(rows).tolist(), np.asarray(cols).tolist())))
    g.es["weight"] = np.asarray(w).tolist()
    random.seed(seed)  # python-igraph draws from Python's `random`
    return np.array(g.community_leiden(objective_function="modularity", weights="weight",
                                       resolution=resolution, n_iterations=-1).membership)


def leiden_partition_step(root, step: int, hub_cap: int = 30, resolution: float = 1.0, seed: int = 42) -> dict:
    """Leiden communities on the step projection. Independent of risk scores."""
    proj = step_projection(root, step, hub_cap)
    n = len(proj["tx"])
    membership = leiden_membership(n, proj["rows"], proj["cols"], proj["w"], resolution, seed)
    sizes = np.bincount(membership)
    stats = {**proj["stats"], "n_communities": int(len(sizes)), "largest_community": int(sizes.max()),
             "singleton_communities": int((sizes == 1).sum())}
    return {"tx": proj["tx"], "membership": membership, "stats": stats}


def select_leiden(parts: dict, scores: pd.DataFrame, alloc: dict, top_m: int = 5) -> pd.DataFrame:
    """Rank communities by risk, then fill each step's budget.

    Community risk = mean of its top_m logits; communities with fewer than top_m members are padded
    with the step's median logit (so tiny communities cannot win just by being small).
    Communities are taken whole in risk order; the last one is truncated by logit order.
    """
    out = []
    for t in sorted(parts):
        if t not in alloc:
            continue
        s = scores[scores.step == t].set_index("tx_global")["logit"]
        d = pd.DataFrame({"tx_global": parts[t]["tx"], "comm": parts[t]["membership"]})
        d["logit"] = s.reindex(d["tx_global"]).to_numpy()
        assert d["logit"].notna().all(), f"missing scores in step {t}"
        med = float(d["logit"].median())
        d = d.sort_values(["comm", "logit", "tx_global"], ascending=[True, False, True], kind="mergesort")
        top = d.groupby("comm").head(top_m)
        risk = (top.groupby("comm")["logit"].sum() + (top_m - top.groupby("comm").size()) * med) / top_m
        cd = pd.DataFrame({"network_risk": risk, "network_size": d.groupby("comm").size(),
                           "first_tx": d.groupby("comm")["tx_global"].min()}).reset_index()
        cd = cd.sort_values(["network_risk", "first_tx"], ascending=[False, True], kind="mergesort")
        cd["comm_rank"] = np.arange(1, len(cd) + 1)
        d = d.merge(cd[["comm", "network_risk", "network_size", "comm_rank"]], on="comm")
        d = d.sort_values(["comm_rank", "logit", "tx_global"], ascending=[True, False, True],
                          kind="mergesort").head(alloc[t]).copy()
        d["network_id"] = str(t) + "_" + d["comm"].astype(str)
        d["step"] = t
        d["target_step"] = t
        d["rank"] = np.arange(1, len(d) + 1)
        out.append(d[["tx_global", "step", "target_step", "rank", "network_id", "network_risk", "network_size"]])
    return pd.concat(out, ignore_index=True)
