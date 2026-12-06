"""Experiment 7, phase C: FinTrace risk-aware subgraph discovery.

Seeds are the highest-logit transactions of a step. Each seed grows into a small subgraph by best-first
expansion over (a) direct TX-TX links and (b) shared addresses (TX -> address -> TX, address degree
capped), at most `max_hops` hops (one hop = one TX-to-TX step through either relation). Candidates are
prioritised by within-step risk percentile, cosine similarity of the TX embedding to the seed embedding
(same model, same step) and link type. Every transaction belongs to at most one subgraph. Subgraphs are
ranked by a size-normalised network score and fill the step budget. No labels are used anywhere here.

Limitations (by design of this first version): expansion stays inside one step, so there is no
earlier-step context and the time-proximity term is constant (omitted); direction of TT links is kept in
the data but traversal is undirected (reverse traversal is not evidence of reverse money flow).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .network_data import load_model_step


@dataclass(frozen=True)
class FinTraceConfig:
    seed_fraction: float = 0.2   # seeds per step = ceil(seed_fraction * step budget)
    max_size: int = 5            # maximum transactions per subgraph (seed included)
    max_hops: int = 2
    w_risk: float = 0.5
    w_sim: float = 0.3
    w_link: float = 0.2
    tt_bonus: float = 1.0        # link bonus for a direct TX-TX neighbour
    addr_bonus: float = 0.5      # link bonus for a shared-address-only neighbour
    hub_cap: int = 30            # addresses touching more TX than this are ignored
    neighbor_cap: int = 50       # at most this many candidates considered per expanded node
    top_m: int = 3               # network score = mean of the top_m member logits (median-padded)


def step_context(root, model: str, step: int, hub_cap: int = 30) -> dict:
    """Everything needed to expand inside one step (all arrays use local indices)."""
    root = Path(root)
    with np.load(root / "graph" / f"step_{step:02d}.npz", allow_pickle=False) as g:
        tx, n_addr = g["tx_global"], len(g["addr_global"])
        tt, inp, out = g["tt"], g["inp"], g["out"]
    z = load_model_step(root, model, step)
    assert np.array_equal(z["tx_global"], tx), "embedding/graph misalignment"
    n = len(tx)
    T = sparse.csr_matrix((np.ones(tt.shape[1]), (tt[0], tt[1])), shape=(n, n))
    T = ((T + T.T) > 0).astype(np.int8).tocsr()
    T.setdiag(0)
    T.eliminate_zeros()
    inc = np.stack([np.concatenate([inp[0], out[1]]), np.concatenate([inp[1], out[0]])], 1)
    if len(inc):
        inc = np.unique(inc, axis=0)
    deg = np.bincount(inc[:, 0], minlength=n_addr) if len(inc) else np.zeros(n_addr, dtype=np.int64)
    inc = inc[((deg >= 2) & (deg <= hub_cap))[inc[:, 0]]] if len(inc) else inc
    M = sparse.csr_matrix((np.ones(len(inc)), (inc[:, 1], inc[:, 0])), shape=(n, max(n_addr, 1)))
    A = (M @ M.T > 0).astype(np.int8).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    zz = z["tx_z"].astype(np.float64)
    zz = zz / np.maximum(np.linalg.norm(zz, axis=1, keepdims=True), 1e-12)
    logit = z["logit"].astype(np.float64)
    pct = pd.Series(logit).rank(pct=True, method="average").to_numpy()
    return {"step": step, "tx": tx, "logit": logit, "pct": pct, "Z": zz, "tt": T, "addr": A}


def _neighbors(adj, u: int) -> np.ndarray:
    return adj.indices[adj.indptr[u]:adj.indptr[u + 1]]


def build_subgraphs(ctx: dict, cfg: FinTraceConfig, n_seeds: int) -> list:
    """Greedy, deterministic subgraph growth from the top-logit seeds."""
    n = len(ctx["tx"])
    logit, pct, Z = ctx["logit"], ctx["pct"], ctx["Z"]
    covered = np.zeros(n, dtype=bool)
    subs = []
    for seed in np.lexsort((ctx["tx"], -logit)):          # logit desc, tx_global asc
        if len(subs) >= n_seeds:
            break
        if covered[seed]:                                  # already inside an earlier seed's subgraph
            continue
        members, hops, frontier = [int(seed)], [0], {}
        covered[seed] = True

        def expand(u: int, h: int):
            if h >= cfg.max_hops:
                return
            nb_tt, nb_ad = _neighbors(ctx["tt"], u), _neighbors(ctx["addr"], u)
            cand = np.union1d(nb_tt, nb_ad)
            cand = cand[~covered[cand]]
            if len(cand) > cfg.neighbor_cap:               # deterministic cap: highest risk percentile first
                cand = cand[np.lexsort((cand, -pct[cand]))[:cfg.neighbor_cap]]
            if not len(cand):
                return
            sim = (Z[cand] @ Z[seed] + 1.0) / 2.0
            link = np.where(np.isin(cand, nb_tt), cfg.tt_bonus, cfg.addr_bonus)
            prio = cfg.w_risk * pct[cand] + cfg.w_sim * sim + cfg.w_link * link
            for v, p in zip(cand.tolist(), prio.tolist()):
                if v not in frontier or p > frontier[v][0]:
                    frontier[v] = (p, h + 1)

        expand(int(seed), 0)
        while len(members) < cfg.max_size and frontier:
            v, (p, h) = max(frontier.items(), key=lambda kv: (kv[1][0], -kv[0]))
            del frontier[v]
            if covered[v]:
                continue
            members.append(v); hops.append(h); covered[v] = True
            expand(v, h)
        subs.append({"seed": int(seed), "members": members, "hops": hops})
    return subs


def network_score(logits: np.ndarray, median: float, top_m: int) -> float:
    """Mean of the top_m member logits; missing slots padded with the step median (size-normalised)."""
    top = np.sort(logits)[::-1][:top_m]
    return float((top.sum() + (top_m - len(top)) * median) / top_m)


def select_fintrace(ctxs: dict, alloc: dict, cfg: FinTraceConfig) -> pd.DataFrame:
    """Per-step budgets. Subgraphs are taken whole in network-score order; the last one is truncated in
    addition order. If the subgraphs do not fill the budget, the remainder is filled with the highest-logit
    unselected transactions and flagged source='fill' (so the budget stays comparable)."""
    out = []
    for t in sorted(ctxs):
        B = alloc.get(t, 0)
        if B <= 0:
            continue
        ctx = ctxs[t]
        subs = build_subgraphs(ctx, cfg, math.ceil(cfg.seed_fraction * B))
        med = float(np.median(ctx["logit"]))
        for s in subs:
            s["score"] = network_score(ctx["logit"][s["members"]], med, cfg.top_m)
        subs.sort(key=lambda s: (-s["score"], int(ctx["tx"][s["seed"]])))
        rows = []
        for s in subs:
            for v, h in zip(s["members"], s["hops"]):
                if len(rows) >= B:
                    break
                rows.append((v, "subgraph", h, f"{t}_{int(ctx['tx'][s['seed']])}", s["score"], len(s["members"])))
        if len(rows) < B:
            taken = {r[0] for r in rows}
            for v in np.lexsort((ctx["tx"], -ctx["logit"])):
                if len(rows) >= B:
                    break
                if int(v) not in taken:
                    rows.append((int(v), "fill", -1, "", np.nan, 0))
        d = pd.DataFrame(rows, columns=["local", "source", "hop", "network_id", "network_risk", "network_size"])
        d["tx_global"] = ctx["tx"][d["local"].to_numpy()]
        d["step"] = t
        d["target_step"] = t
        d["rank"] = np.arange(1, len(d) + 1)
        out.append(d.drop(columns="local"))
    return pd.concat(out, ignore_index=True)
