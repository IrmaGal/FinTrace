"""Experiment 7, phase D: network tables (members, edges) and fixed-rule visualisation.

Labels are only used for display and for the post-hoc choice of *which* networks to draw, after the
selection is frozen. Directions and input/output roles are preserved in the edge tables.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

EDGE_COLS = ["relation", "source_type", "source_id", "destination_type", "destination_id"]


def step_edge_tables(root, step: int):
    with np.load(Path(root) / "graph" / f"step_{step:02d}.npz", allow_pickle=False) as g:
        tx, addr, tt, inp, out = g["tx_global"], g["addr_global"], g["tt"], g["inp"], g["out"]
    return (pd.DataFrame({"src": tx[tt[0]], "dst": tx[tt[1]]}),
            pd.DataFrame({"addr": addr[inp[0]], "tx": tx[inp[1]]}),
            pd.DataFrame({"tx": tx[out[0]], "addr": addr[out[1]]}))


def network_edges(tables, members) -> pd.DataFrame:
    """Original directed relations among a network's transactions. An address is included only when at
    least two distinct member transactions touch it; input and output roles stay separate."""
    tt, inp, out = tables
    m = set(int(x) for x in members)
    tt = tt[tt.src.isin(m) & tt.dst.isin(m)]
    inp, out = inp[inp.tx.isin(m)], out[out.tx.isin(m)]
    touch = pd.concat([inp[["addr", "tx"]], out[["addr", "tx"]]]).drop_duplicates().groupby("addr").tx.nunique()
    keep = set(touch[touch >= 2].index.tolist())
    inp, out = inp[inp.addr.isin(keep)], out[out.addr.isin(keep)]
    parts = [pd.DataFrame({"relation": "tt", "source_type": "tx", "source_id": tt.src.to_numpy(),
                           "destination_type": "tx", "destination_id": tt.dst.to_numpy()}),
             pd.DataFrame({"relation": "inp", "source_type": "addr", "source_id": inp.addr.to_numpy(),
                           "destination_type": "tx", "destination_id": inp.tx.to_numpy()}),
             pd.DataFrame({"relation": "out", "source_type": "tx", "source_id": out.tx.to_numpy(),
                           "destination_type": "addr", "destination_id": out.addr.to_numpy()})]
    return pd.concat(parts, ignore_index=True)[EDGE_COLS]


def network_tables(root, selection: pd.DataFrame):
    """From a FinTrace/Leiden selection (columns tx_global, step, rank, network_id, network_risk,
    network_size, method, model) build candidate_networks, network_members and network_edges."""
    sel = selection[selection["network_id"].fillna("") != ""]
    nets = (sel.groupby("network_id").agg(step=("step", "first"), risk=("network_risk", "first"),
                                          method=("method", "first"), model=("model", "first"),
                                          size=("tx_global", "size"), original_size=("network_size", "first"))
            .reset_index().sort_values(["risk", "network_id"], ascending=[False, True]))
    members, edges = [], []
    for step, grp in sel.groupby("step"):
        tables = step_edge_tables(root, int(step))
        for nid, g in grp.groupby("network_id"):
            members.append(pd.DataFrame({"network_id": nid, "node_type": "tx", "global_id": g.tx_global.to_numpy(),
                                         "step": int(step), "rank": g["rank"].to_numpy()}))
            e = network_edges(tables, g.tx_global.to_numpy())
            for a in sorted(set(e[e.source_type == "addr"].source_id) | set(e[e.destination_type == "addr"].destination_id)):
                members.append(pd.DataFrame({"network_id": [nid], "node_type": ["addr"], "global_id": [a],
                                             "step": [int(step)], "rank": [np.nan]}))
            edges.append(e.assign(network_id=nid, step=int(step)))
    return (nets, pd.concat(members, ignore_index=True) if members else pd.DataFrame(),
            pd.concat(edges, ignore_index=True) if edges else pd.DataFrame())


def choose_panels(nets: pd.DataFrame) -> list:
    """Fixed, label-aware-only-for-two-panels selection of networks to draw (not cherry-picked successes).
    `nets` needs network_id, risk, n_illicit, n_licit, size. Returns [(title, network_id)], skipping absent cases."""
    d = nets[nets["size"] >= 3].sort_values(["risk", "network_id"], ascending=[False, True]).reset_index(drop=True)
    out = []
    if len(d) >= 1:
        out.append(("Highest network score", d.network_id[0]))
    if len(d) >= 2:
        out.append(("2nd highest network score", d.network_id[1]))
    if len(d) >= 3:
        out.append(("Median network score", d.network_id[len(d) // 2]))
        out.append(("Lowest network score", d.network_id[len(d) - 1]))
    best = d.sort_values(["n_illicit", "risk", "network_id"], ascending=[False, False, True])
    if len(best) and best.n_illicit.iloc[0] > 0:
        out.append(("Most known illicit", best.network_id.iloc[0]))
    fail = d[(d.n_illicit == 0) & (d.n_licit >= 2)].sort_values(["n_licit", "risk", "network_id"], ascending=[False, False, True])
    if len(fail):
        out.append(("Failure: known licit, no illicit", fail.network_id.iloc[0]))
    seen, uniq = set(), []
    for t, nid in out:  # a network may qualify for several rules; draw each once
        if nid not in seen:
            seen.add(nid)
            uniq.append((t, nid))
    return uniq


ILLICIT, LICIT, UNKNOWN, INK, SURFACE = "#eb6834", "#2a78d6", "#8a8984", "#0b0b0b", "#fcfcfb"


def plot_panels(panels, edges: pd.DataFrame, label_of: dict, path, cols: int = 3):
    """panels: [(title, network_id)]; label_of: tx_global -> y in {1,0,-1}. Shapes + colour encode the label."""
    import igraph as ig
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows = max(1, -(-len(panels) // cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.6 * rows), facecolor=SURFACE, squeeze=False)
    style = {1: (ILLICIT, "D", "illicit (known)"), 0: (LICIT, "o", "licit (known)"), -1: (UNKNOWN, "s", "unknown")}
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, nid) in zip(axes.ravel(), panels):
        e = edges[edges.network_id == nid]
        nodes = sorted({("tx", int(i)) for i in e[e.source_type == "tx"].source_id} |
                       {("tx", int(i)) for i in e[e.destination_type == "tx"].destination_id} |
                       {("addr", int(i)) for i in e[e.source_type == "addr"].source_id} |
                       {("addr", int(i)) for i in e[e.destination_type == "addr"].destination_id})
        ax.set_title(f"{title}\n{nid}", color=INK, fontsize=10)
        if not nodes:
            ax.text(0.5, 0.5, "no relations among members", ha="center", color=INK, transform=ax.transAxes)
            continue
        pos = {k: i for i, k in enumerate(nodes)}
        g = ig.Graph(n=len(nodes), edges=[(pos[(r.source_type, int(r.source_id))], pos[(r.destination_type, int(r.destination_id))])
                                          for r in e.itertuples()])
        random.seed(0)
        xy = np.array(g.layout("fr"))
        for r in e.itertuples():
            a, b = xy[pos[(r.source_type, int(r.source_id))]], xy[pos[(r.destination_type, int(r.destination_id))]]
            ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="#52514e", lw=0.8,
                                                           linestyle="-" if r.relation == "tt" else ":", shrinkA=6, shrinkB=6))
        for (kind, gid), i in pos.items():
            if kind == "addr":
                ax.scatter(*xy[i], s=26, marker="^", c="white", edgecolors=INK, linewidths=0.8, zorder=3)
            else:
                c, mk, _ = style[int(label_of.get(gid, -1))]
                ax.scatter(*xy[i], s=90, marker=mk, c=c, edgecolors=SURFACE, linewidths=1.5, zorder=3)
    handles = [Line2D([], [], marker=m, color="none", markerfacecolor=c, markeredgecolor=SURFACE, markersize=9, label=t)
               for c, m, t in style.values()]
    handles += [Line2D([], [], marker="^", color="none", markerfacecolor="white", markeredgecolor=INK, label="address"),
                Line2D([], [], color="#52514e", lw=1, label="TX->TX link"),
                Line2D([], [], color="#52514e", lw=1, linestyle=":", label="address role (input in / output out)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, labelcolor=INK, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
