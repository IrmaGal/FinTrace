"""Tests for Experiment 8 phase F (synthetic motif benchmark)."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("xgboost")

from fingraph import subgraph_synthetic as syn  # noqa: E402


def is_dag(edges, n) -> bool:
    indeg = np.zeros(n, int)
    out = {i: [] for i in range(n)}
    for u, v in edges:
        out[u].append(v)
        indeg[v] += 1
    stack, seen = [i for i in range(n) if indeg[i] == 0], 0
    while stack:
        u = stack.pop()
        seen += 1
        for v in out[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)
    return seen == n


def test_motif_edge_counts_and_shape():
    n = 8
    assert len(syn.motif_edges("chain", n)) == n - 1 and len(syn.motif_edges("fan_in", n)) == n - 1
    assert len(syn.motif_edges("fan_out", n)) == n - 1 and len(syn.motif_edges("diamond", n)) == 2 * (n - 2)
    assert {v for _, v in syn.motif_edges("fan_in", n)} == {n - 1} and {u for u, _ in syn.motif_edges("fan_out", n)} == {0}


def test_groups_are_always_acyclic_without_self_loops_for_every_kind_and_noise_level():
    rng = np.random.RandomState(0)
    for kind in syn.CLASSES:
        for noise in (0.0, 0.3, 0.6, 0.9):
            for _ in range(25):
                n = int(rng.randint(6, 40))
                edges, N = syn.make_group(rng, kind, n, noise)
                assert N == n + int(round(noise * n)) and is_dag(edges, N)
                assert all(u != v for u, v in edges) and len(set(edges)) == len(edges)


def test_dataset_is_balanced_reproducible_and_splits_use_different_seeds():
    a, b = syn.make_dataset("train", 10), syn.make_dataset("train", 10)
    assert a["meta"].equals(b["meta"]) and np.array_equal(a["tt"], b["tt"])
    assert a["meta"].y.value_counts().to_dict() == {0: 10, 1: 10, 2: 10, 3: 10}
    t = syn.make_dataset("test", 10)
    assert not a["meta"][["n_motif", "noise"]].equals(t["meta"][["n_motif", "noise"]])
    large = syn.make_dataset("test_large", 10)["meta"]
    assert large.n_motif.min() >= 21 and a["meta"].n_motif.max() <= 20          # sizes never seen in training
    # size and noise are identically distributed across classes (no shortcut through size)
    m = syn.make_dataset("train", 200)["meta"]
    means = m.groupby("y").n_motif.mean()
    assert means.max() - means.min() < 2.0


def test_undirected_features_cannot_tell_fan_in_from_fan_out_but_directed_can():
    rng = np.random.RandomState(1)
    rows = {}
    for kind in ("fan_in", "fan_out"):
        edges, N = syn.make_group(rng, kind, 10, 0.0, drop=0.0, extra=0.0)
        mem = pd.DataFrame({"network_id": "g", "step": 1, "tx_global": range(N)})
        ds = {"meta": pd.DataFrame({"network_id": ["g"], "y": [0], "kind": [kind], "n_motif": [10], "noise": [0.0]}),
              "mem": mem, "tt": np.array(edges).T.astype(np.int64), "n_tx": N}
        rows[kind] = syn.featurize(ds)[0].iloc[0]
    assert np.allclose(rows["fan_in"][syn.UNDIRECTED_FEATURES].astype(float), rows["fan_out"][syn.UNDIRECTED_FEATURES].astype(float))
    assert rows["fan_in"].in_deg_max == 9 and rows["fan_in"].out_deg_max == 1
    assert rows["fan_out"].in_deg_max == 1 and rows["fan_out"].out_deg_max == 9


def test_direction_matters_for_tabular_model():
    sizes = {"train": 120, "test": 100}
    tr = syn.featurize(syn.make_dataset("train", sizes["train"]))[0]
    te = syn.featurize(syn.make_dataset("test", sizes["test"]))[0]
    acc = {}
    for name, cols in (("directed", syn.DIRECTED_FEATURES), ("undirected", syn.UNDIRECTED_FEATURES)):
        P = syn.predict_xgb(tr, {"t": te}, cols, 0)["t"]
        acc[name] = float((P.argmax(1) == te.y.to_numpy()).mean())
    assert acc["directed"] > 0.6 and acc["directed"] - acc["undirected"] > 0.1


def test_run_phase_f_tiny_end_to_end(tmp_path):
    res = syn.run_phase_f(tmp_path, seeds=(1,), n_per_class={"train": 40, "val": 15, "test": 15, "test_large": 10}, log=None)
    m = res["metrics"]
    assert set(m.model) == {"size_control", "S1", "S1_undirected", "S3"} and set(m.split) == {"val", "test", "test_large"}
    sc = m[(m.model == "size_control") & (m.split == "test") & (m.noise == "all")].accuracy.iloc[0]
    assert sc < 0.6                                                  # size alone is near chance (0.25)
    assert (res["confusion"].groupby(["model", "split"]).apply(lambda d: d[[c for c in d if c.startswith("pred_")]].to_numpy().sum()) > 0).all()
    for f in ("synthetic_metrics.csv", "synthetic_confusion.csv", "synthetic_config.json", "phase08_F_synthetic.zip"):
        assert (tmp_path / "F_synthetic" / f).exists(), f
    assert res["config"]["tx_cycles"] is False
