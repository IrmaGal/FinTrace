"""Experiment 8, phase C1: structural features of candidate groups (no labels, no scores, no training).

Everything is computed from the graph snapshot of the group's own step (links never cross steps), plus one
cutoff-safe history feature (was an address seen in an EARLIER step). Nothing here reads labels or model scores;
`assert_no_forbidden_columns` guards against label-derived columns ever entering the feature tables.

Outputs per run:
  group_features   one row per group (inputs for S1 / S2 / size control)
  node_features    one row per member TX (node inputs for S3)
  group_tt_edges   internal TX->TX links per group (graph for S3), original direction kept
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .network_data import EXPECTED
from .subgraph_candidates import load_settings
from .subgraph_data import export_root

SIZE_FEATURES = ["n_tx", "n_addr"]
HISTORY_FEATURES = ["share_addr_seen_before"]      # grows with time -> kept separate, decided in C2
STRUCTURE_FEATURES = [
    "n_in_inc", "n_out_inc", "n_tt_internal", "n_tt_boundary", "internal_edge_share", "tt_density", "tt_mean_deg",
    "in_deg_max", "out_deg_max", "in_deg_std", "out_deg_std", "share_branch", "share_merge", "share_isolated",
    "n_components", "largest_comp_share", "n_addr_shared", "share_addr_shared", "share_addr_both_roles",
    "n_addr_hub", "share_addr_hub", "mean_log_addr_deg", "inc_per_addr", "addr_per_tx", "has_addr",
]
ALL_FEATURES = SIZE_FEATURES + STRUCTURE_FEATURES + HISTORY_FEATURES
NODE_FEATURES = ["tt_in_int", "tt_out_int", "tt_in_all", "tt_out_all", "n_in_addr", "n_out_addr",
                 "max_log_addr_deg", "mean_log_addr_deg"]
SHARE_COLUMNS = ["internal_edge_share", "tt_density", "share_branch", "share_merge", "share_isolated",
                 "largest_comp_share", "share_addr_shared", "share_addr_both_roles", "share_addr_hub",
                 "share_addr_seen_before", "has_addr"]
FORBIDDEN = {"y", "proxy_y", "status", "I", "L", "U", "K", "c", "r", "known_fraction", "illicit_fraction_known",
             "label_used_for_fit", "predicted", "score", "logit", "n_illicit", "n_licit", "n_unknown"}


def assert_no_forbidden_columns(df: pd.DataFrame) -> None:
    bad = FORBIDDEN & set(df.columns)
    assert not bad, f"label/score-derived columns must not be features: {sorted(bad)}"


def _uniq(a: np.ndarray) -> np.ndarray:
    return a if len(a) == 0 else np.unique(a, axis=0)


def _bc(x, G: int) -> np.ndarray:
    """bincount that is safe for empty / object-typed inputs."""
    return np.bincount(np.asarray(x, dtype=np.int64), minlength=G)


def _per_group(s: pd.Series, G: int, fill=0.0) -> np.ndarray:
    return s.reindex(range(G)).fillna(fill).to_numpy(dtype=float)


def step_features(tx, addr, tt, inp, out, mem: pd.DataFrame, step: int, seen_before, hub_cap: int = 30):
    """Features of every group of ONE step. `mem` has network_id and tx_global; `seen_before[i]` says whether
    local address i appeared in an earlier step. Returns (groups, nodes, edges) DataFrames."""
    n = len(tx)
    loc = pd.Series(np.arange(n), index=tx).reindex(mem.tx_global.to_numpy()).to_numpy()
    assert not np.isnan(loc.astype(float)).any(), "member TX not in step graph"
    loc = loc.astype(np.int64)
    codes, ids = pd.factorize(mem.network_id.to_numpy())
    G = len(ids)
    g = np.full(n, -1, dtype=np.int64)
    g[loc] = codes
    n_tx = np.bincount(codes, minlength=G)

    # ---- TX -> TX links (deduplicated, no self loops)
    e = _uniq(np.asarray(tt).T)
    e = e[e[:, 0] != e[:, 1]]
    src, dst = e[:, 0], e[:, 1]
    out_all, in_all = np.bincount(src, minlength=n), np.bincount(dst, minlength=n)
    internal = (g[src] >= 0) & (g[src] == g[dst])
    isrc, idst = src[internal], dst[internal]
    n_int = np.bincount(g[isrc], minlength=G)
    cross = ~internal
    s_in, d_in = g[src][cross], g[dst][cross]
    n_bnd = np.bincount(s_in[s_in >= 0], minlength=G) + np.bincount(d_in[d_in >= 0], minlength=G)
    out_int, in_int = np.bincount(isrc, minlength=n), np.bincount(idst, minlength=n)
    nd = pd.DataFrame({"g": codes, "out": out_int[loc], "inn": in_int[loc]})
    grp = nd.groupby("g")
    if len(isrc):
        _, lab = connected_components(sparse.csr_matrix((np.ones(len(isrc)), (isrc, idst)), shape=(n, n)), directed=False)
    else:
        lab = np.arange(n)
    cd = pd.DataFrame({"g": codes, "c": lab[loc]})
    n_comp = _per_group(cd.groupby("g").c.nunique(), G)
    largest = _per_group(cd.groupby(["g", "c"]).size().groupby("g").max(), G)

    # ---- address incidences (distinct (address, TX) pairs; address degree = distinct TX in the step)
    pin = _uniq(np.stack([inp[0], inp[1]], 1)) if inp.shape[1] else np.empty((0, 2), np.int64)
    pout = _uniq(np.stack([out[1], out[0]], 1)) if out.shape[1] else np.empty((0, 2), np.int64)
    allp = _uniq(np.concatenate([pin, pout]))
    adeg = np.bincount(allp[:, 0], minlength=len(addr))
    logdeg = np.log1p(adeg)
    nodes_ad = pd.DataFrame({"tx": allp[:, 1], "ld": logdeg[allp[:, 0]]}).groupby("tx").ld.agg(["max", "mean"])
    nodes_ad = nodes_ad.reindex(range(n)).fillna(0.0)

    ga = pd.DataFrame({"g": g[allp[:, 1]], "a": allp[:, 0], "t": allp[:, 1]})
    ga = ga[ga.g >= 0]
    ug = ga.drop_duplicates(["g", "a"])
    n_addr = _bc(ug.g.to_numpy(), G)
    shared = _per_group((ga.groupby(["g", "a"]).size() >= 2).groupby("g").sum(), G)
    hub = _bc(ug.g[adeg[ug.a.to_numpy()] > hub_cap].to_numpy(), G)
    seen = np.asarray(seen_before)[ug.a.to_numpy()].astype(float)
    mean_ld = _per_group(pd.Series(logdeg[ug.a.to_numpy()]).groupby(ug.g.to_numpy()).mean(), G)
    seen_sh = _per_group(pd.Series(seen).groupby(ug.g.to_numpy()).mean(), G)
    gin = pd.DataFrame({"g": g[pin[:, 1]], "a": pin[:, 0]}).query("g >= 0").drop_duplicates()
    gout = pd.DataFrame({"g": g[pout[:, 1]], "a": pout[:, 0]}).query("g >= 0").drop_duplicates()
    both = _bc(gin.merge(gout, on=["g", "a"]).g.to_numpy(), G)
    n_in_inc = _bc(g[pin[:, 1]][g[pin[:, 1]] >= 0], G)
    n_out_inc = _bc(g[pout[:, 1]][g[pout[:, 1]] >= 0], G)

    def div(a, b):
        return np.where(b > 0, a / np.maximum(b, 1), 0.0)

    groups = pd.DataFrame({
        "network_id": ids, "step": step, "n_tx": n_tx, "n_addr": n_addr, "n_in_inc": n_in_inc, "n_out_inc": n_out_inc,
        "n_tt_internal": n_int, "n_tt_boundary": n_bnd, "internal_edge_share": div(n_int, n_int + n_bnd),
        "tt_density": div(n_int, n_tx * (n_tx - 1)), "tt_mean_deg": div(n_int, n_tx),
        "in_deg_max": _per_group(grp.inn.max(), G), "out_deg_max": _per_group(grp.out.max(), G),
        "in_deg_std": _per_group(nd.groupby("g").inn.std(ddof=0), G), "out_deg_std": _per_group(grp.out.std(ddof=0), G),
        "share_branch": _per_group(nd.assign(v=nd.out >= 2).groupby("g").v.mean(), G),
        "share_merge": _per_group(nd.assign(v=nd.inn >= 2).groupby("g").v.mean(), G),
        "share_isolated": _per_group(nd.assign(v=(nd.out + nd.inn) == 0).groupby("g").v.mean(), G),
        "n_components": n_comp, "largest_comp_share": div(largest, n_tx), "n_addr_shared": shared,
        "share_addr_shared": div(shared, n_addr), "share_addr_both_roles": div(both, n_addr),
        "n_addr_hub": hub, "share_addr_hub": div(hub, n_addr), "mean_log_addr_deg": mean_ld,
        "inc_per_addr": div(n_in_inc + n_out_inc, n_addr), "addr_per_tx": div(n_addr, n_tx),
        "has_addr": (n_addr > 0).astype(float), "share_addr_seen_before": seen_sh})
    nodes = pd.DataFrame({
        "network_id": mem.network_id.to_numpy(), "step": step, "tx_global": mem.tx_global.to_numpy(),
        "tt_in_int": in_int[loc], "tt_out_int": out_int[loc], "tt_in_all": in_all[loc], "tt_out_all": out_all[loc],
        "n_in_addr": np.bincount(pin[:, 1], minlength=n)[loc], "n_out_addr": np.bincount(pout[:, 1], minlength=n)[loc],
        "max_log_addr_deg": nodes_ad["max"].to_numpy()[loc], "mean_log_addr_deg": nodes_ad["mean"].to_numpy()[loc]})
    edges = pd.DataFrame({"network_id": ids[g[isrc]], "step": step, "src_tx": tx[isrc], "dst_tx": tx[idst]})
    return groups, nodes, edges


def first_seen_steps(exports, steps) -> pd.Series:
    """Earliest step in which each address appears (address global id -> step)."""
    parts = []
    for s in steps:
        with np.load(Path(exports) / "graph" / f"step_{s:02d}.npz", allow_pickle=False) as z:
            parts.append(pd.DataFrame({"a": z["addr_global"], "s": s}))
    return pd.concat(parts).groupby("a").s.min()


def build_features(exports, members: pd.DataFrame, hub_cap: int = 30, steps=None, log=None) -> dict:
    steps = sorted(members.step.unique()) if steps is None else list(steps)
    fs = first_seen_steps(exports, range(1, EXPECTED["steps"] + 1))
    gs, ns, es = [], [], []
    for s in steps:
        with np.load(Path(exports) / "graph" / f"step_{int(s):02d}.npz", allow_pickle=False) as z:
            tx, addr, tt, inp, out = z["tx_global"], z["addr_global"], z["tt"], z["inp"], z["out"]
        seen_before = fs.reindex(addr).to_numpy() < s
        a, b, c = step_features(tx, addr, tt, inp, out, members[members.step == s], int(s), seen_before, hub_cap)
        gs.append(a), ns.append(b), es.append(c)
        if log:
            log(f"step {int(s):02d}: {len(a)} groups")
    return {"groups": pd.concat(gs, ignore_index=True), "nodes": pd.concat(ns, ignore_index=True),
            "edges": pd.concat(es, ignore_index=True)}


def feature_checks(res: dict, members: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    gdf, nodes, edges = res["groups"], res["nodes"], res["edges"]
    rows = []

    def add(name, ok, detail=""):
        rows.append({"check": name, "passed": bool(ok), "detail": str(detail)})

    elig = candidates[candidates.n_tx >= 3]
    add("one feature row per group with >= 3 TX", len(gdf) == len(elig) and set(gdf.network_id) == set(elig.network_id), len(gdf))
    add("n_tx equals the candidate table", (gdf.set_index("network_id").n_tx
                                            == elig.set_index("network_id").n_tx.reindex(gdf.network_id)).all())
    add("one node row per member TX", len(nodes) == len(members) and nodes.tx_global.is_unique, len(nodes))
    add("no NaN / inf in features", bool(np.isfinite(gdf[ALL_FEATURES].to_numpy(dtype=float)).all()))
    add("no NaN / inf in node features", bool(np.isfinite(nodes[NODE_FEATURES].to_numpy(dtype=float)).all()))
    add("share features within [0, 1]", bool(((gdf[SHARE_COLUMNS] >= 0) & (gdf[SHARE_COLUMNS] <= 1)).all().all()))
    ne = edges.groupby("network_id").size().reindex(gdf.network_id).fillna(0).to_numpy()
    add("internal link count equals edge table rows", (ne == gdf.n_tt_internal.to_numpy()).all())
    add("edge table has no duplicate links", not edges.duplicated(["src_tx", "dst_tx"]).any())
    add("no label / score columns in feature tables", not (FORBIDDEN & (set(gdf.columns) | set(nodes.columns))))
    return pd.DataFrame(rows)


def feature_summaries(gdf: pd.DataFrame, candidates: pd.DataFrame):
    d = gdf if "split" in gdf else gdf.merge(candidates[["network_id", "split"]], on="network_id")
    long = d.melt(id_vars=["network_id", "split"], value_vars=ALL_FEATURES, var_name="feature")
    summ = long.groupby(["feature", "split"]).value.agg(["mean", "median", "min", "max"]).unstack("split")
    summ.columns = [f"{stat}_{split}" for stat, split in summ.columns]
    corr = pd.DataFrame({"feature": ALL_FEATURES,
                         "spearman_with_step": [d[f].corr(d["step"], method="spearman") for f in ALL_FEATURES]})
    return summ.reset_index(), corr.sort_values("spearman_with_step", key=abs, ascending=False)


def run_phase_c1(drive_root, out_dir, steps=None, log=print) -> dict:
    """Build feature tables for all groups (all splits; no labels or scores are touched)."""
    out_dir = Path(out_dir)
    cand = pd.read_csv(out_dir / "candidates.csv")
    mem = pd.read_csv(out_dir / "members.csv")
    hub_cap = load_settings(drive_root)["hub_cap"]
    res = build_features(export_root(drive_root), mem, hub_cap, steps, log)
    res["groups"] = res["groups"].merge(cand[["network_id", "split"]], on="network_id")
    if steps is None:
        res["checks"] = feature_checks(res, mem, cand)
    else:  # partial runs (tests) are compared with the matching subset only
        sub = cand[cand.step.isin(list(steps))]
        res["checks"] = feature_checks(res, mem[mem.step.isin(list(steps))], sub)
    assert_no_forbidden_columns(res["groups"])
    res["summary"], res["step_corr"] = feature_summaries(res["groups"], cand)
    res["passed"] = bool(res["checks"].passed.all())
    for name, key in (("group_features.csv", "groups"), ("node_features.csv", "nodes"), ("group_tt_edges.csv", "edges"),
                      ("feature_summary.csv", "summary"), ("feature_step_corr.csv", "step_corr"),
                      ("checks_c1.csv", "checks")):
        res[key].to_csv(out_dir / name, index=False)
    (out_dir / "c1_config.json").write_text(json.dumps({
        "hub_cap": hub_cap, "size_features": SIZE_FEATURES, "structure_features": STRUCTURE_FEATURES,
        "history_features": HISTORY_FEATURES, "node_features": NODE_FEATURES, "labels_read": False,
        "scores_read": False, "step_not_a_feature": True}, indent=2))
    z = out_dir / "phase08_C1_features.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for n in ("c1_config.json", "checks_c1.csv", "feature_summary.csv", "feature_step_corr.csv"):
            f.write(out_dir / n, n)
    res["zip"] = z
    return res
