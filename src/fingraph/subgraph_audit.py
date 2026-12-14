"""Experiment 8, phase B2 (part 1): address overlap between splits and near-duplicate groups.

Labels are not used here. Transactions never overlap between groups or splits (a TX belongs to one step and
one Leiden community), so the real leakage risk is the same ADDRESS appearing in groups of different splits.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


def group_addresses(exports, members: pd.DataFrame) -> pd.DataFrame:
    """Unique (network_id, addr_global) pairs: every address touched (as input or output) by a member TX."""
    parts = []
    for step, mem in members.groupby("step"):
        with np.load(Path(exports) / "graph" / f"step_{int(step):02d}.npz", allow_pickle=False) as g:
            tx, addr, inp, out = g["tx_global"], g["addr_global"], g["inp"], g["out"]
        gid = pd.Series(mem.network_id.to_numpy(), index=mem.tx_global.to_numpy())  # tx_global is unique per step
        inc_tx = np.concatenate([inp[1], out[0]])      # inp: address -> TX, out: TX -> address
        inc_addr = np.concatenate([inp[0], out[1]])
        net = gid.reindex(tx[inc_tx]).to_numpy()
        ok = pd.notna(net)
        parts.append(pd.DataFrame({"network_id": net[ok], "addr_global": addr[inc_addr[ok]]}).drop_duplicates())
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["network_id", "addr_global"])


def address_counts(group_addr: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """Unique addresses per group (0 for groups without any)."""
    n = group_addr.groupby("network_id").size()
    return pd.DataFrame({"network_id": candidates.network_id,
                         "n_addr": n.reindex(candidates.network_id).fillna(0).astype(int).to_numpy()})


def address_overlap(group_addr: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """How many addresses of a later split already appear in groups of earlier splits."""
    split = candidates.set_index("network_id")["split"]
    ga = group_addr.assign(split=split.reindex(group_addr.network_id).to_numpy())
    sets = {s: set(ga.loc[ga.split == s, "addr_global"]) for s in ("train", "val", "test")}
    sets["train+val"] = sets["train"] | sets["val"]
    rows = []
    for later, earlier in (("val", "train"), ("test", "train"), ("test", "val"), ("test", "train+val")):
        shared = len(sets[later] & sets[earlier])
        rows.append({"later_split": later, "earlier_split": earlier, "n_addr_later": len(sets[later]),
                     "n_shared": shared, "share_of_later": shared / len(sets[later]) if sets[later] else float("nan")})
    return pd.DataFrame(rows)


def near_duplicate_pairs(group_addr: pd.DataFrame, candidates: pd.DataFrame, threshold: float = 0.8) -> pd.DataFrame:
    """Group pairs whose address sets have Jaccard >= threshold."""
    cols = ["group_a", "group_b", "jaccard", "split_a", "split_b", "same_split"]
    if group_addr.empty:
        return pd.DataFrame(columns=cols)
    ids, ri = np.unique(group_addr.network_id.to_numpy(), return_inverse=True)
    _, ci = np.unique(group_addr.addr_global.to_numpy(), return_inverse=True)
    M = sparse.csr_matrix((np.ones(len(ri)), (ri, ci)), shape=(len(ids), ci.max() + 1))
    inter = sparse.triu(M @ M.T, k=1).tocoo()
    n = np.asarray(M.sum(axis=1)).ravel()
    jac = inter.data / (n[inter.row] + n[inter.col] - inter.data)
    keep = jac >= threshold
    split = candidates.set_index("network_id")["split"]
    a, b = ids[inter.row[keep]], ids[inter.col[keep]]
    out = pd.DataFrame({"group_a": a, "group_b": b, "jaccard": jac[keep],
                        "split_a": split.reindex(a).to_numpy(), "split_b": split.reindex(b).to_numpy()})
    out["same_split"] = out.split_a == out.split_b
    return out[cols].sort_values(["jaccard", "group_a"], ascending=[False, True]).reset_index(drop=True)


def duplicate_group_ids(pairs: pd.DataFrame, candidates: pd.DataFrame) -> list:
    """Within one split, of each near-duplicate pair the LATER group (by step, then id) is dropped from the
    count of distinct examples. Cross-split pairs are only reported (they are a leakage note, not dropped)."""
    key = candidates.set_index("network_id")["step"]
    drop = set()
    for r in pairs[pairs.same_split].itertuples():
        drop.add(max((r.group_a, r.group_b), key=lambda g: (int(key[g]), g)))
    return sorted(drop)
