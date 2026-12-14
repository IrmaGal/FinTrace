"""Tests for Experiment 8 phase C1 (structural group features). Hand-computed on a 6-TX toy step."""
import json

import numpy as np
import pandas as pd
import pytest

from fingraph import subgraph_data as sd
from fingraph import subgraph_features as sf

# step 7: TX 10..15 (local 0..5); group A = TX 10,11,12; group B = TX 13,14,15.
TX = np.array([10, 11, 12, 13, 14, 15])
ADDR = np.array([100, 101, 102])
# TT local: 0->1 (twice: duplicate), 1->2, 2->3 (A->B boundary), 3->4, 5->5 (self loop, ignored)
TT = np.array([[0, 0, 1, 2, 3, 5], [1, 1, 2, 3, 4, 5]])
INP = np.array([[0, 0, 1], [0, 2, 3]])      # address -> TX : a0->t0, a0->t2, a1->t3
OUT = np.array([[2, 3], [0, 2]])            # TX -> address : t2->a0, t3->a2
MEM = pd.DataFrame({"network_id": ["A"] * 3 + ["B"] * 3, "step": 7, "tx_global": TX})
SEEN = np.array([True, False, False])       # a0 was seen in an earlier step


def run_step(hub_cap=30):
    g, n, e = sf.step_features(TX, ADDR, TT, INP, OUT, MEM, 7, SEEN, hub_cap)
    return g.set_index("network_id"), n, e


def test_group_structure_counts_ignore_duplicates_and_self_loops():
    g, _, _ = run_step()
    a, b = g.loc["A"], g.loc["B"]
    assert (a.n_tt_internal, a.n_tt_boundary, b.n_tt_internal, b.n_tt_boundary) == (2, 1, 1, 1)
    assert a.tt_density == pytest.approx(2 / 6) and b.tt_density == pytest.approx(1 / 6)
    assert a.internal_edge_share == pytest.approx(2 / 3)
    assert (a.n_components, b.n_components) == (1, 2)
    assert b.largest_comp_share == pytest.approx(2 / 3) and b.share_isolated == pytest.approx(1 / 3)
    assert a.out_deg_max == 1 and a.share_branch == 0 and a.share_merge == 0


def test_group_address_features():
    g, _, _ = run_step()
    a, b = g.loc["A"], g.loc["B"]
    assert (a.n_addr, a.n_in_inc, a.n_out_inc) == (1, 2, 1)
    assert (a.n_addr_shared, a.share_addr_both_roles) == (1, 1.0)      # a0 touched by two TX, input and output
    assert (b.n_addr, b.n_in_inc, b.n_out_inc, b.n_addr_shared, b.share_addr_both_roles) == (2, 1, 1, 0, 0.0)
    assert a.share_addr_seen_before == 1.0 and b.share_addr_seen_before == 0.0
    assert a.mean_log_addr_deg == pytest.approx(np.log1p(2)) and a.has_addr == 1.0
    assert a.addr_per_tx == pytest.approx(1 / 3) and a.inc_per_addr == 3.0


def test_hub_cap_counts_hub_addresses():
    g, _, _ = run_step(hub_cap=1)       # a0 touches 2 TX -> hub when the cap is 1
    assert g.loc["A", "n_addr_hub"] == 1 and g.loc["A", "share_addr_hub"] == 1.0
    assert g.loc["B", "n_addr_hub"] == 0


def test_node_and_edge_tables_keep_direction_and_membership():
    _, n, e = run_step()
    t12 = n[n.tx_global == 12].iloc[0]
    assert (t12.tt_in_int, t12.tt_out_int, t12.tt_in_all, t12.tt_out_all) == (1, 0, 1, 1)   # 12 -> 13 leaves the group
    assert (t12.n_in_addr, t12.n_out_addr) == (1, 1)
    t15 = n[n.tx_global == 15].iloc[0]                                  # isolated, no address: zeros, not NaN
    assert t15[sf.NODE_FEATURES].tolist() == [0.0] * len(sf.NODE_FEATURES)
    assert sorted(map(tuple, e[["network_id", "src_tx", "dst_tx"]].to_numpy().tolist())) == [
        ("A", 10, 11), ("A", 11, 12), ("B", 13, 14)]


def test_empty_step_without_links_does_not_crash():
    mem = pd.DataFrame({"network_id": ["A"] * 3, "step": 1, "tx_global": [1, 2, 3]})
    z = np.empty((2, 0), dtype=np.int64)
    g, n, e = sf.step_features(np.array([1, 2, 3]), np.array([], dtype=np.int64), z, z, z, mem, 1, np.array([], bool))
    r = g.iloc[0]
    assert (r.n_addr, r.has_addr, r.n_tt_internal, r.n_components, r.share_isolated) == (0, 0.0, 0, 3, 1.0)
    assert np.isfinite(g[sf.ALL_FEATURES].to_numpy(dtype=float)).all() and e.empty


def test_forbidden_columns_are_rejected():
    sf.assert_no_forbidden_columns(pd.DataFrame({"n_tx": [1]}))
    for bad in ("y", "proxy_y", "I", "logit", "label_used_for_fit"):
        with pytest.raises(AssertionError):
            sf.assert_no_forbidden_columns(pd.DataFrame({bad: [1]}))
    assert not (sf.FORBIDDEN & set(sf.ALL_FEATURES + sf.NODE_FEATURES))


def test_run_phase_c1_end_to_end_without_any_label_or_score_file(tmp_path, monkeypatch):
    ex, out, e7 = sd.export_root(tmp_path), tmp_path / "out", sd.exp7_root(tmp_path)
    (ex / "graph").mkdir(parents=True)
    out.mkdir()
    (e7 / "B_baselines").mkdir(parents=True)
    (e7 / "B_baselines" / "config.json").write_text(json.dumps({"hub_cap": 30, "resolution": 1.0, "leiden_seed": 42}))
    np.savez(ex / "graph" / "step_07.npz", tx_global=TX, addr_global=ADDR, tt=TT, inp=INP, out=OUT)
    pd.DataFrame({"network_id": ["A", "B"], "step": 7, "split": "train", "n_tx": 3, "size_class": "eligible"}
                 ).to_csv(out / "candidates.csv", index=False)
    MEM.to_csv(out / "members.csv", index=False)
    # address first-seen history (address 100 existed at step 3); the full 49-step scan is replaced for the toy export
    monkeypatch.setattr(sf, "first_seen_steps", lambda exports, steps: pd.Series({100: 3, 101: 7, 102: 7}))
    res = sf.run_phase_c1(tmp_path, out, log=None)
    assert res["passed"], res["checks"][~res["checks"].passed]
    g = res["groups"].set_index("network_id")
    assert g.loc["A", "share_addr_seen_before"] == 1.0 and g.loc["B", "share_addr_seen_before"] == 0.0
    for f in ("group_features.csv", "node_features.csv", "group_tt_edges.csv", "feature_summary.csv",
              "feature_step_corr.csv", "checks_c1.csv", "c1_config.json", "phase08_C1_features.zip"):
        assert (out / f).exists(), f
    cfg = json.loads((out / "c1_config.json").read_text())
    assert cfg["labels_read"] is False and cfg["scores_read"] is False
