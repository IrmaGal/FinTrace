"""Experiment 7, phase D: controlled synthetic motif benchmark (structure + risk-score simulation only).

No GNN is retrained and no learned vector is invented: every synthetic transaction gets an identical
embedding, so the embedding-similarity term of the FinTrace priority is constant here and effectively
switched off (only risk and link type act). Motifs are directed TX-TX structures inserted into a random
sparse background graph; their members receive elevated logits with a configurable signal fraction.
This is a separate benchmark from Elliptic++ and says nothing about real Bitcoin flows or real cases.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .network_discovery import leiden_membership, score_only_global, select_leiden
from .network_fintrace import FinTraceConfig, select_fintrace

MOTIFS = ("chain", "fan_in", "fan_out", "cycle")


def motif_edges(kind: str, nodes: list) -> list:
    if kind == "chain":
        return [(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)]
    if kind == "fan_in":
        return [(u, nodes[-1]) for u in nodes[:-1]]
    if kind == "fan_out":
        return [(nodes[0], v) for v in nodes[1:]]
    if kind == "cycle":
        return [(nodes[i], nodes[(i + 1) % len(nodes)]) for i in range(len(nodes))]
    raise ValueError(kind)


def _sym(n: int, edges) -> sparse.csr_matrix:
    e = np.asarray(list(edges), dtype=np.int64).reshape(-1, 2)
    e = e[e[:, 0] != e[:, 1]]
    A = sparse.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return ((A + A.T) > 0).astype(np.int8).tocsr()


def make_synthetic(seed: int, n_bg: int = 3000, motif_size: int = 8, copies: int = 3,
                   signal_frac: float = 0.6, delta: float = 2.0, attach_prob: float = 0.0) -> dict:
    """Background graph + motifs. Background logits ~ N(0,1); a `signal_frac` share of each motif's members
    gets N(delta,1). With probability `attach_prob` each motif node gets one extra TT link to a random
    background node (fuzzy motif boundary)."""
    rng = np.random.default_rng(seed)
    motifs, nxt = [], n_bg
    for kind in MOTIFS:
        for _ in range(copies):
            nodes = list(range(nxt, nxt + motif_size))
            nxt += motif_size
            motifs.append({"kind": kind, "nodes": nodes, "edges": motif_edges(kind, nodes)})
    n = nxt
    logit = rng.normal(0.0, 1.0, n)
    for m in motifs:
        k = max(1, int(round(signal_frac * len(m["nodes"]))))
        sig = rng.choice(m["nodes"], size=k, replace=False)
        logit[sig] = rng.normal(delta, 1.0, k)
    tt = [tuple(e) for e in rng.integers(0, n_bg, (int(1.5 * n_bg), 2))]
    addr = [tuple(e) for e in rng.integers(0, n_bg, (n_bg, 2))]
    for m in motifs:
        tt += m["edges"]
        for v in m["nodes"]:
            if rng.random() < attach_prob:
                tt.append((v, int(rng.integers(0, n_bg))))
    z = np.ones((n, 4)) / 2.0  # identical, unit-norm embeddings -> similarity term constant
    ctx = {"step": 1, "tx": np.arange(n), "logit": logit,
           "pct": pd.Series(logit).rank(pct=True, method="average").to_numpy(),
           "Z": z, "tt": _sym(n, tt), "addr": _sym(n, addr)}
    return {"ctx": ctx, "motifs": motifs, "n": n}


def run_methods(syn: dict, B: int, cfg: FinTraceConfig, leiden_seed: int = 42, top_m: int = 5) -> dict:
    """Selected transaction ids per method, same budget B."""
    ctx, n = syn["ctx"], syn["n"]
    scores = pd.DataFrame({"tx_global": ctx["tx"], "step": 1, "logit": ctx["logit"]})
    W = sparse.triu((ctx["tt"] + ctx["addr"]).astype(float), k=1).tocoo()
    mem = leiden_membership(n, W.row, W.col, W.data, 1.0, leiden_seed)
    return {
        "score_only": score_only_global(scores, [1], B)["tx_global"].to_numpy(),
        "leiden": select_leiden({1: {"tx": ctx["tx"], "membership": mem}}, scores, {1: B}, top_m)["tx_global"].to_numpy(),
        "fintrace": select_fintrace({1: ctx}, {1: B}, cfg)["tx_global"].to_numpy(),
    }


def recovery_metrics(syn: dict, selected, cover_threshold: float = 0.8) -> dict:
    """Node/edge precision-recall, recovery rate, IoU of the best-matching connected group per motif.

    Candidate groups = connected components of the selected nodes in the induced (TT + address) graph, the
    same definition for every method. Each motif is matched once, to its best-IoU component."""
    n, ctx = syn["n"], syn["ctx"]
    sel = np.zeros(n, dtype=bool)
    sel[np.asarray(selected, dtype=np.int64)] = True
    motif_mask = np.zeros(n, dtype=bool)
    for m in syn["motifs"]:
        motif_mask[m["nodes"]] = True
    hit = int((sel & motif_mask).sum())
    idx = np.flatnonzero(sel)
    comp = np.full(n, -1, dtype=np.int64)
    if len(idx):
        adj = ((ctx["tt"] + ctx["addr"]) > 0).tocsr()[idx][:, idx]
        _, lab = connected_components(adj, directed=False)
        comp[idx] = lab
        csize = np.bincount(lab)
    edges = [e for m in syn["motifs"] for e in m["edges"]]
    ious, extras, recovered = [], [], []
    for m in syn["motifs"]:
        nodes = np.array(m["nodes"])
        recovered.append(sel[nodes].mean() >= cover_threshold)
        best, extra = 0.0, np.nan
        for c in set(comp[nodes][comp[nodes] >= 0].tolist()):
            inter = int((comp[nodes] == c).sum())
            iou = inter / (csize[c] + len(nodes) - inter)
            if iou > best:
                best, extra = iou, float(csize[c] - inter)
        ious.append(best)
        if not np.isnan(extra):
            extras.append(extra)
    return {"n_selected": int(sel.sum()),
            "node_precision": hit / sel.sum() if sel.sum() else np.nan,
            "node_recall": hit / motif_mask.sum(),
            "edge_recall": float(np.mean([sel[a] and sel[b] for a, b in edges])),
            "recovery_rate": float(np.mean(recovered)),
            "mean_best_iou": float(np.mean(ious)),
            "mean_extra_nodes": float(np.mean(extras)) if extras else np.nan}


def run_grid(cfg: FinTraceConfig, seeds=range(5), signal_fracs=(0.3, 0.6, 1.0), attach_probs=(0.0, 0.3),
             budget_mult: float = 1.5, **gen_kwargs) -> pd.DataFrame:
    rows = []
    for sf in signal_fracs:
        for ap in attach_probs:
            for s in seeds:
                syn = make_synthetic(s, signal_frac=sf, attach_prob=ap, **gen_kwargs)
                B = int(budget_mult * sum(len(m["nodes"]) for m in syn["motifs"]))
                for method, sel in run_methods(syn, B, cfg).items():
                    rows.append({"signal_frac": sf, "attach_prob": ap, "seed": s, "method": method,
                                 "budget": B, **recovery_metrics(syn, sel)})
    return pd.DataFrame(rows)
