"""Small visual demo of the selection algorithms from Experiment 7."""

import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fingraph.network_discovery import (
    leiden_membership,
    score_only_global,
    select_leiden
)
from fingraph.network_fintrace import FinTraceConfig, select_fintrace
from fingraph.network_synthetic import motif_edges, recovery_metrics

CFG = FinTraceConfig(
    seed_fraction=0.2,
    max_size=10,
    w_risk=0.3,
    w_sim=0.5,
    w_link=0.2
)

N_BG = 12
SIZE = 6
N = N_BG + 3 * SIZE

def adjacency(edges):
    pairs = np.array(sorted(edges), dtype=int).reshape(-1, 2)
    a = sparse.csr_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
        shape=(N, N)
    )
    return ((a + a.T) > 0).astype(np.int8).tocsr()

def make_example(seed, signal):
    rng = np.random.default_rng(seed)
    tt, addr, motifs = set(), set(), []

    def background_edges(count):
        pairs = set()
        while len(pairs) < count:
            a, b = sorted(rng.choice(N_BG, 2, replace=False))
            pairs.add((int(a), int(b)))
        return pairs

    tt.update(background_edges(12))
    addr.update(background_edges(5))

    for i, kind in enumerate(("chain", "fan_in", "fan_out")):
        members = list(
            range(N_BG + i * SIZE, N_BG + (i + 1) * SIZE)
        )
        links = motif_edges(kind, members)
        motifs.append({
            "kind": kind,
            "nodes": members,
            "edges": links
        })
        tt.update(links)

        for v in rng.choice(members, 2, replace=False):
            b = int(rng.integers(N_BG))
            tt.add(tuple(sorted((int(v), b))))

    logits = rng.normal(0, 1, N)

    for motif in motifs:
        order = rng.permutation(motif["nodes"])
        logits[order[:signal]] += 2.0

    ctx = {
        "step": 1,
        "tx": np.arange(N),
        "logit": logits,
        "pct": pd.Series(logits).rank(pct=True).to_numpy(),
        "Z": np.full((N, 4), 0.5),
        "tt": adjacency(tt),
        "addr": adjacency(addr)
    }

    return {
        "ctx": ctx,
        "motifs": motifs,
        "n": N
    }, sorted(tt), sorted(addr)

def node_positions():
    positions = [
        (60 + 132 * (i % 6), 42 if i < 6 else 378)
        for i in range(N_BG)
    ]

    for g in range(3):
        cx = 150 + 275 * g

        for j in range(SIZE):
            angle = -math.pi / 2 + j * 2 * math.pi / SIZE
            positions.append((
                round(cx + 88 * math.cos(angle)),
                round(210 + 88 * math.sin(angle))
            ))

    return positions

def run_network_lab(seed=42, budget=12, signal=4):
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Neispravan seed.")

    if type(budget) is not int or budget not in (6, 12, 18):
        raise ValueError("Neispravan budžet.")

    if type(signal) is not int or signal not in (2, 4, 6):
        raise ValueError("Neispravan nivo signala.")

    syn, tt, addr = make_example(seed, signal)
    ctx = syn["ctx"]

    scores = pd.DataFrame({
        "tx_global": ctx["tx"],
        "step": 1,
        "logit": ctx["logit"]
    })

    w = sparse.triu(
        (ctx["tt"] + ctx["addr"]).astype(float),
        k=1
    ).tocoo()

    membership = leiden_membership(
        N,
        w.row,
        w.col,
        w.data,
        resolution=1.0,
        seed=42
    )

    results = {
        "score": score_only_global(scores, [1], budget),
        "leiden": select_leiden(
            {1: {
                "tx": ctx["tx"],
                "membership": membership
            }},
            scores,
            {1: budget},
            top_m=5
        ),
        "fintrace": select_fintrace(
            {1: ctx},
            {1: budget},
            CFG
        )
    }

    positions = node_positions()
    targets = {
        v for m in syn["motifs"] for v in m["nodes"]
    }
    motif_map = {
        v: m["kind"]
        for m in syn["motifs"]
        for v in m["nodes"]
    }

    nodes = [
        {
            "id": i,
            "label": f"T{i + 1}",
            "x": x,
            "y": y,
            "score": float(1 / (1 + np.exp(-ctx["logit"][i]))),
            "target": i in targets,
            "motif": motif_map.get(i),
            "community": int(membership[i])
        }
        for i, (x, y) in enumerate(positions)
    ]

    methods = {}

    for key, frame in results.items():
        ids = frame["tx_global"].astype(int).tolist()
        metrics = recovery_metrics(syn, ids)

        methods[key] = {
            "selected": ids,
            "hits": len(targets.intersection(ids)),
            "recall": float(metrics["node_recall"]),
            "edge_recall": float(metrics["edge_recall"]),
            "recovered": float(metrics["recovery_rate"]),
            "entries": [
                {
                    "id": int(row.tx_global),
                    "rank": int(row.rank),
                    "source": getattr(row, "source", ""),
                    "group": str(getattr(row, "network_id", "")),
                    "hop": int(getattr(row, "hop", -1))
                }
                for row in frame.itertuples(index=False)
            ]
        }

    return {
        "nodes": nodes,
        "edges": [
            {
                "source": a,
                "target": b,
                "kind": "tt"
            }
            for a, b in tt
        ] + [
            {
                "source": a,
                "target": b,
                "kind": "address"
            }
            for a, b in addr
        ],
        "methods": methods,
        "budget": budget,
        "target_count": len(targets),
        "seed": seed,
        "signal": signal
    }