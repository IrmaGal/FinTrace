"""Tests for Experiment 8 phase C2 (baseline models, time-forward evaluation, bootstrap)."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("xgboost")
import torch  # noqa: E402

from fingraph import subgraph_data as sd  # noqa: E402
from fingraph import subgraph_features as sf  # noqa: E402
from fingraph import subgraph_models as sm  # noqa: E402
from fingraph import subgraph_training as st  # noqa: E402


# ----------------------------------------------------------------------------- preprocessing

def test_standardizer_uses_training_statistics_only():
    tr, te = np.array([[0.0], [1.0], [3.0]]), np.array([[100.0]])
    mu, sd_ = sm.fit_standardizer(tr)
    z = sm.apply_standardizer(te, mu, sd_)
    assert np.isfinite(z).all() and z[0, 0] > 3                      # the unseen large value is NOT re-centred
    mu2, sd2 = sm.fit_standardizer(np.ones((4, 1)))                  # constant column must not divide by zero
    assert np.isfinite(sm.apply_standardizer(np.ones((2, 1)), mu2, sd2)).all()


def test_inner_split_keeps_time_order_and_guards_classes():
    steps = np.repeat(np.arange(1, 11), 4)
    y = np.tile([1, 0, 0, 1], 10)
    tr = pd.DataFrame({"step": steps, "y": y})
    fit, hold = sm.inner_split(tr, 0.2)
    assert tr.step.to_numpy()[fit].max() < tr.step.to_numpy()[hold].min()
    assert len(fit) + len(hold) == len(tr)
    one_class = tr.assign(y=np.where(tr.step > 8, 0, tr.y))        # hold-out would have no positive
    assert sm.inner_split(one_class, 0.2)[1] is None


def test_s0_is_mean_of_three_highest_logits():
    mem = pd.DataFrame({"network_id": ["a"] * 4 + ["b"] * 3, "step": 1, "tx_global": range(7)})
    sc = pd.DataFrame({"tx_global": range(7), "logit": [1.0, 5.0, 3.0, 4.0, -1.0, 0.0, 2.0]})
    s0 = st.top3_logit_mean(mem, sc)
    assert s0["a"] == pytest.approx((5 + 4 + 3) / 3) and s0["b"] == pytest.approx(1 / 3)


# ----------------------------------------------------------------------------- graphs / model

def test_graph_store_local_indices_and_group_without_links():
    nodes = pd.DataFrame({"network_id": ["a", "a", "a", "b", "b", "b"], "tx_global": [30, 10, 20, 7, 8, 9]})
    for f in sf.NODE_FEATURES:
        nodes[f] = 1.0
    edges = pd.DataFrame({"network_id": ["a", "a"], "src_tx": [10, 20], "dst_tx": [20, 30]})
    store = st.build_graph_store(nodes, edges, {"a", "b"})
    X, s, d = store["a"]
    assert X.shape == (3, len(sf.NODE_FEATURES)) and s.tolist() == [0, 1] and d.tolist() == [1, 2]   # sorted by tx_global
    assert store["b"][1].size == 0 and store["b"][1].dtype == np.int64


def small_graph_data(perm=None):
    X = np.arange(15, dtype=np.float32).reshape(5, 3) / 10
    src, dst = np.array([0, 1, 2]), np.array([1, 2, 3])               # node 4 is isolated
    if perm is not None:
        inv = np.argsort(perm)
        X, src, dst = X[perm], inv[src], inv[dst]
    return sm.GraphData([(X, src.astype(np.int64), dst.astype(np.int64))], np.array([[0.5, -0.5]]), sm.get_device())


def test_collate_offsets_edges_between_graphs():
    g = [(np.zeros((2, 3), np.float32), np.array([0]), np.array([1])), (np.zeros((3, 3), np.float32), np.array([1]), np.array([2]))]
    b = sm.GraphData(g, np.zeros((2, 2)), sm.get_device()).batch([0, 1])
    assert b["src"].tolist() == [0, 3] and b["dst"].tolist() == [1, 4] and b["batch"].tolist() == [0, 0, 1, 1, 1]


def test_sage_shape_no_nan_and_node_order_invariance():
    torch.manual_seed(0)
    model = sm.make_sage(3, 8, 0.3).to(sm.get_device()).eval()
    a = small_graph_data()
    with torch.no_grad():
        out = model(a.batch([0]))
        out_perm = model(small_graph_data(perm=np.array([3, 0, 4, 2, 1])).batch([0]))
        empty = sm.GraphData([(np.ones((3, 3), np.float32), np.empty(0, np.int64), np.empty(0, np.int64))],
                             np.zeros((1, 2)), sm.get_device())
        out_empty = model(empty.batch([0]))
    assert out.shape == (1,) and torch.isfinite(out).all() and torch.isfinite(out_empty).all()
    assert torch.allclose(out, out_perm, atol=1e-5)                  # readout does not depend on node order


def test_mlp_training_learns_a_separable_toy_problem():
    from sklearn.metrics import average_precision_score
    rng = np.random.RandomState(0)
    X = rng.randn(240, 3)
    y = (X[:, 0] > 0).astype(int)
    dev = sm.get_device()
    torch.manual_seed(0)
    model = sm.make_mlp(3, 16, 0.0).to(dev)
    data = sm.TabData(X, dev)
    sm.train_torch(model, data, y, np.arange(180), np.arange(180, 240), seed=0)
    ap = average_precision_score(y[180:], sm.predict_proba(model, sm.TabData(X[180:], dev)))
    assert ap > 0.85


# ----------------------------------------------------------------------------- bootstrap / metrics

def test_bootstrap_paired_difference_is_positive_for_a_better_model():
    rng = np.random.RandomState(1)
    y = np.array([1] * 20 + [0] * 80)
    good = y + 0.2 * rng.randn(100)
    bad = rng.randn(100)
    b = st.bootstrap(y, {"size_control": bad, "m": good}, n_boot=200, seed=3)
    assert b["m"]["delta_lo"] > 0 and b["m"]["ap_lo"] > b["size_control"]["ap_lo"]
    assert np.isnan(b["size_control"]["delta_vs_ref_mean"])


def test_metrics_table_marks_in_sample_s0_and_handles_single_class_band():
    rows = []
    for ev in ("official_val", "cv_fold1"):
        for i in range(12):
            for m, s in (("size_control", i % 5), ("S0", i % 3)):
                rows.append({"eval_set": ev, "model": m, "seed": -1, "network_id": f"{ev}{i}", "y": int(i % 4 == 0),
                             "score": float(s), "n_tx": 10 if i < 6 else 150})
    tbl, band = st.metrics_tables(pd.DataFrame(rows), {}, n_boot=20)
    s0 = tbl[tbl.model == "S0"].set_index("eval_set")
    assert s0.loc["official_val", "note"] == "" and "in-sample" in s0.loc["cv_fold1", "note"]
    assert "cv_pooled" in set(tbl.eval_set)
    assert band[(band.size_band == "501+")].AP.isna().all()          # no group in this band -> NA, not 0


# ----------------------------------------------------------------------------- end to end (toy tree)

def build_c2_tree(tmp_path):
    out, ex = tmp_path / "out", sd.export_root(tmp_path)
    out.mkdir()
    (ex / "RATH-Temporal").mkdir(parents=True)
    rng = np.random.RandomState(0)
    gf, tg, mem, nodes, edges, scores, tx = [], [], [], [], [], [], 0
    for step in range(1, 42):
        for k in (0, 1):
            gid, y = f"L{step:02d}_{k}", k
            row = {"network_id": gid, "step": step, "split": "train" if step <= 34 else "val", "n_tx": 4,
                   "n_addr": 5 + 3 * y + rng.randint(0, 3)}
            row.update({f: rng.rand() + 2.0 * y for f in sf.ALL_FEATURES if f not in row})
            row["has_addr"] = 1.0
            gf.append(row)
            tg.append({"network_id": gid, "step": step, "split": row["split"], "n_tx": 4, "proxy_y": float(y)})
            ids = list(range(tx, tx + 4))
            tx += 4
            for j, t in enumerate(ids):
                mem.append({"network_id": gid, "step": step, "tx_global": t})
                nodes.append({"network_id": gid, "step": step, "tx_global": t, **{f: rng.rand() + y for f in sf.NODE_FEATURES}})
                scores.append({"tx_global": t, "step": step, "logit": rng.randn() + 2.0 * y})
                if j < 3:
                    edges.append({"network_id": gid, "step": step, "src_tx": t, "dst_tx": t + 1})
    gf.append({"network_id": "X_mixed", "step": 3, "split": "train", "n_tx": 4, "n_addr": 5, **{f: 0.0 for f in sf.ALL_FEATURES if f not in ("n_tx", "n_addr")}})
    tg.append({"network_id": "X_mixed", "step": 3, "split": "train", "n_tx": 4, "proxy_y": np.nan})   # mixed -> excluded
    pd.DataFrame(gf).to_csv(out / "group_features.csv", index=False)
    pd.DataFrame(tg).query("split == 'train'").to_csv(out / "proxy_targets_train.csv", index=False)
    pd.DataFrame(tg).query("split == 'val'").to_csv(out / "proxy_targets_val.csv", index=False)
    pd.DataFrame(mem).to_csv(out / "members.csv", index=False)
    pd.DataFrame(nodes).to_csv(out / "node_features.csv", index=False)
    pd.DataFrame(edges).to_csv(out / "group_tt_edges.csv", index=False)
    pd.DataFrame(scores).to_csv(ex / "RATH-Temporal" / "all_scores.csv", index=False)
    return out


def test_run_phase_c2_toy_end_to_end_never_needs_test_labels(tmp_path):
    out = build_c2_tree(tmp_path)
    assert not (out / "proxy_targets_test.csv").exists()               # proves the run does not read it
    res = st.run_phase_c2(tmp_path, out, seeds=(1, 2), n_boot=20, log=None)
    c = res["counts"].set_index("eval_set")
    assert not c.skipped.any() and c.loc["official_val", "test_pos"] == 7 and c.loc["official_val", "test_neg"] == 7
    assert set(res["metrics"].model) == set(st.MODELS) and "cv_pooled" in set(res["metrics"].eval_set)
    m = res["metrics"].set_index(["eval_set", "model"])
    assert m.loc[("official_val", "S1"), "AP"] > 0.9                    # separable by construction
    assert m.loc[("official_val", "S3"), "n_pos"] == 7
    assert res["config"]["test_split_used"] is False and "has_addr" not in res["config"]["model_features"]
    assert "step" not in res["config"]["model_features"]
    for f in ("c2_metrics.csv", "c2_metrics_by_band.csv", "c2_predictions.csv", "c2_config.json", "phase08_C_baselines.zip"):
        assert (out / f).exists(), f
    assert (res["model_info"].set_index("model").loc["S3", "n_params"]) > 0


def test_fold_is_skipped_when_training_has_too_few_positives(tmp_path):
    out = build_c2_tree(tmp_path)
    tg = pd.read_csv(out / "proxy_targets_train.csv")
    tg.loc[tg.step <= 10, "proxy_y"] = 0.0                             # fold 1 has no positive training group
    tg.to_csv(out / "proxy_targets_train.csv", index=False)
    res = st.run_phase_c2(tmp_path, out, models=("size_control", "S0", "S1"), seeds=(1,), n_boot=10, log=None)
    c = res["counts"].set_index("eval_set")
    assert bool(c.loc["cv_fold1", "skipped"]) and not bool(c.loc["cv_fold2", "skipped"])
    assert "cv_fold1" not in set(res["metrics"].eval_set)
