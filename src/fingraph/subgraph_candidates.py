"""Experiment 8, phase B1: candidate groups from Leiden on ALL 49 steps. No labels are read here.

Why Leiden: it ignores risk scores and labels, so the candidates cannot inherit the "too good" in-sample scores
of steps 1-34, and it was the only Experiment 7 method with a signal in steps 43-49. Settings are copied from
the Experiment 7 config (`B_baselines/config.json`), not chosen here.

B1 only BUILDS and MEASURES the groups. What to do with oversized groups is decided afterwards (B2), once the
size distribution has been seen. The bounds below are reference classes, nothing is dropped or cut here.
"""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .network_data import EXPECTED
from .subgraph_data import exp7_root, export_root

MIN_SIZE, MAX_SIZE = 3, 100  # handoff 8 development bounds (3-100 TX); used for classes only in B1
SIZE_BINS = ((1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 49), (50, 100), (101, 200), (201, 500), (501, None))


def split_of_step(step: int) -> str:
    """Chronological split: train 1-34, validation 35-41, test 42-49."""
    return "train" if step <= 34 else "val" if step <= 41 else "test"


def size_class(n: int) -> str:
    if n == 1:
        return "singleton"
    if n < MIN_SIZE:
        return "pair"
    return "eligible" if n <= MAX_SIZE else "oversized"


def bin_label(lo: int, hi) -> str:
    return f"{lo}" if hi == lo else (f"{lo}+" if hi is None else f"{lo}-{hi}")


def load_settings(drive_root) -> dict:
    """Leiden settings exactly as used in Experiment 7 phase B."""
    cfg = json.loads((exp7_root(drive_root) / "B_baselines" / "config.json").read_text())
    return {"hub_cap": cfg["hub_cap"], "resolution": cfg["resolution"], "leiden_seed": cfg["leiden_seed"]}


def build_candidates(exports, settings: dict, steps=None, partition_fn=None, log=None) -> dict:
    """Leiden communities per step -> candidates (every community), members (communities with >= MIN_SIZE TX).

    `partition_fn(exports, step, hub_cap, resolution, seed)` -> {'tx', 'membership', 'stats'}; defaults to the
    Experiment 7 function (needs igraph) and is injectable for tests.
    """
    if partition_fn is None:
        from .network_discovery import leiden_partition_step as partition_fn
    cand_rows, member_parts, stat_rows = [], [], []
    for s in (list(steps) if steps is not None else range(1, EXPECTED["steps"] + 1)):
        t0 = time.time()
        p = partition_fn(exports, s, settings["hub_cap"], settings["resolution"], settings["leiden_seed"])
        tx, memb = np.asarray(p["tx"]), np.asarray(p["membership"])
        sizes = np.bincount(memb)
        ids = np.array([f"L{s:02d}_{c}" for c in range(len(sizes))])
        classes = np.array([size_class(int(n)) for n in sizes])
        cand_rows.append(pd.DataFrame({"network_id": ids, "step": s, "split": split_of_step(s),
                                       "n_tx": sizes, "size_class": classes}))
        keep = sizes[memb] >= MIN_SIZE
        member_parts.append(pd.DataFrame({"network_id": ids[memb[keep]], "step": s, "tx_global": tx[keep]}))
        cls_of_tx = classes[memb]
        stat_rows.append({
            "step": s, "split": split_of_step(s), "n_tx": len(tx), "n_communities": len(sizes),
            "n_singletons": int((classes == "singleton").sum()), "n_pairs": int((classes == "pair").sum()),
            "n_eligible": int((classes == "eligible").sum()), "n_oversized": int((classes == "oversized").sum()),
            "largest": int(sizes.max()), "tx_in_eligible": int((cls_of_tx == "eligible").sum()),
            "tx_in_oversized": int((cls_of_tx == "oversized").sum()),
            "share_tx_eligible": float((cls_of_tx == "eligible").mean()), "seconds": round(time.time() - t0, 1)})
        if log:
            log(f"step {s:02d}: {len(sizes)} communities, largest {int(sizes.max())}")
    return {"candidates": pd.concat(cand_rows, ignore_index=True),
            "members": pd.concat(member_parts, ignore_index=True),
            "step_stats": pd.DataFrame(stat_rows)}


def size_distribution(candidates: pd.DataFrame) -> pd.DataFrame:
    """Communities and TX per size bin and split (train / val / test)."""
    rows = []
    for split in ("train", "val", "test"):
        d = candidates[candidates.split == split]
        for lo, hi in SIZE_BINS:
            m = (d.n_tx >= lo) & (d.n_tx <= (hi if hi is not None else np.inf))
            rows.append({"split": split, "size_bin": bin_label(lo, hi), "n_communities": int(m.sum()),
                         "n_tx": int(d.n_tx[m].sum())})
    return pd.DataFrame(rows)


def graph_tx_counts(exports, steps) -> dict:
    """Number of TX per step as stored in the graph export."""
    out = {}
    for s in steps:
        with np.load(Path(exports) / "graph" / f"step_{int(s):02d}.npz", allow_pickle=False) as g:
            out[int(s)] = len(g["tx_global"])
    return out


def consistency_checks(res: dict, n_tx_per_step: dict | None, full_run: bool) -> pd.DataFrame:
    """Every TX in exactly one community; members consistent with candidates; total matches the dataset."""
    c, m, st = res["candidates"], res["members"], res["step_stats"]
    rows = []

    def add(name, ok, detail=""):
        rows.append({"check": name, "passed": bool(ok), "detail": str(detail)})

    add("community sizes sum to TX per step", (c.groupby("step").n_tx.sum().reindex(st.step).to_numpy()
                                               == st.n_tx.to_numpy()).all())
    add("member rows unique (a TX is in at most one candidate)", not m.duplicated(["tx_global"]).any())
    big = c[c.n_tx >= MIN_SIZE]
    add("members table = communities with >= MIN_SIZE TX",
        len(m) == int(big.n_tx.sum()) and set(m.network_id) == set(big.network_id))
    add("candidate ids unique", c.network_id.is_unique)
    if n_tx_per_step is not None:
        add("TX per step equals the graph export", all(n_tx_per_step.get(s) == n for s, n in zip(st.step, st.n_tx)))
    if full_run:
        add(f"all {EXPECTED['steps']} steps and {EXPECTED['n_tx']} TX covered",
            len(st) == EXPECTED["steps"] and int(st.n_tx.sum()) == EXPECTED["n_tx"], int(st.n_tx.sum()))
    return pd.DataFrame(rows)


def run_phase_b1(drive_root, out_dir, steps=None, partition_fn=None, log=print) -> dict:
    """Build candidates for all steps, write them to `out_dir`, return tables + checks + small report ZIP."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exports = export_root(drive_root)
    settings = load_settings(drive_root)
    res = build_candidates(exports, settings, steps, partition_fn, log)
    res["distribution"] = size_distribution(res["candidates"])
    res["oversized"] = res["candidates"][res["candidates"].size_class == "oversized"].sort_values(
        ["n_tx", "network_id"], ascending=[False, True])
    # Real TX count per step from the graph export (independent of the partition), skipped for injected fake partitions.
    n_graph = None if partition_fn is not None else graph_tx_counts(exports, res["step_stats"].step)
    res["checks"] = consistency_checks(res, n_graph, steps is None)
    try:
        import igraph
        ig = igraph.__version__
    except ImportError:
        ig = None
    cfg = {**settings, "objective": "modularity", "source": "exp7 B_baselines/config.json",
           "min_size_reference": MIN_SIZE, "max_size_reference": MAX_SIZE, "nothing_dropped_in_B1": True,
           "split": {"train": "1-34", "val": "35-41", "test": "42-49"}, "igraph": ig, "labels_read": False}
    (out_dir / "b1_config.json").write_text(json.dumps(cfg, indent=2))
    res["candidates"].to_csv(out_dir / "candidates.csv", index=False)
    res["members"].to_csv(out_dir / "members.csv", index=False)
    res["step_stats"].to_csv(out_dir / "size_stats_by_step.csv", index=False)
    res["distribution"].to_csv(out_dir / "size_distribution.csv", index=False)
    res["oversized"].to_csv(out_dir / "oversized_communities.csv", index=False)
    res["checks"].to_csv(out_dir / "checks_b1.csv", index=False)
    res["passed"] = bool(res["checks"].passed.all())
    # Small ZIP only: the big candidates/members tables stay on Drive.
    z = out_dir / "phase08_B1_candidates.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for n in ("b1_config.json", "size_stats_by_step.csv", "size_distribution.csv",
                  "oversized_communities.csv", "checks_b1.csv"):
            f.write(out_dir / n, n)
    res["zip"] = z
    return res
