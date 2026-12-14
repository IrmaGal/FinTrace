"""Tests for Experiment 8 phase A (input audit). They use tiny fake folders and a fake Leiden function."""
import json
import zipfile

import pandas as pd
import pytest

from fingraph import subgraph_data as sd


def make_tree(root, steps_stats=None):
    """Fake Drive root with every required file; returns (exports, exp7) paths."""
    for p in sd.required_files(root):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    ex, e7 = sd.export_root(root), sd.exp7_root(root)
    labels = pd.DataFrame({"tx_global": range(6), "step": [1, 1, 35, 42, 43, 49], "y": [1, 0, 1, 1, -1, 0]})
    labels.to_csv(ex / "graph" / "labels_evaluation_only.csv", index=False)
    stats = pd.DataFrame(steps_stats or [
        dict(step=35, n_tx=10, n_edges=7, hub_addresses_skipped=1, n_communities=4, largest_community=5, singleton_communities=2),
        dict(step=36, n_tx=12, n_edges=9, hub_addresses_skipped=0, n_communities=5, largest_community=6, singleton_communities=1)])
    stats.to_csv(e7 / "B_baselines" / "leiden_partition_stats.csv", index=False)
    (e7 / "B_baselines" / "config.json").write_text(json.dumps({"hub_cap": 30, "resolution": 1.0, "leiden_seed": 42}))
    (e7 / "C_fintrace" / "locked_protocol.json").write_text(json.dumps({"config": "F3"}))
    pd.DataFrame({"network_id": ["a", "b"], "tx_global": [1, 2]}).to_csv(e7 / "D_final" / "candidate_networks.csv", index=False)
    audit = {"passed": True, "checks": [{"check": "c", "passed": True}], "sizes": sd.current_sizes(ex)}
    with zipfile.ZipFile(e7 / "A_audit" / "phase07_A_export_audit.zip", "w") as z:
        z.writestr("audit.json", json.dumps(audit))
    return ex, e7


def fake_partition(step_to_stats):
    def fn(exports, step, hub_cap, resolution, seed):
        assert (hub_cap, resolution, seed) == (30, 1.0, 42)  # Exp7 settings are passed through
        return {"stats": step_to_stats[step]}
    return fn


SAME = {35: dict(n_tx=10, n_edges=7, hub_addresses_skipped=1, n_communities=4, largest_community=5, singleton_communities=2),
        36: dict(n_tx=12, n_edges=9, hub_addresses_skipped=0, n_communities=5, largest_community=6, singleton_communities=1)}
EXP_ILLICIT = {"1-34": 1, "35-41": 1, "42": 1, "43-49": 0}
EXP_TOTALS = {"illicit": 3, "licit": 2, "unknown": 1}


def run(tmp_path, partition=SAME, **kw):
    return sd.run_phase_a(tmp_path, tmp_path / "out", partition_fn=fake_partition(partition),
                          expected_illicit=EXP_ILLICIT, expected_totals=EXP_TOTALS, **kw)


def hard_failed(res):
    c = res["checks"]
    return set(c[(c.severity == "hard") & ~c.passed].check)


def test_compare_sizes():
    d = sd.compare_sizes({"a": 1, "b": 2, "c": 3}, {"a": 1, "b": 5, "d": 9})
    assert d == {"missing": ["c"], "changed": ["b"], "extra": ["d"]}


def test_label_counts_unknown_is_not_licit():
    labels = pd.DataFrame({"step": [1, 1, 1, 42], "y": [1, 0, -1, -1]})
    c = sd.label_counts_by_period(labels).set_index("period")
    assert c.loc["1-34", ["illicit", "licit", "unknown", "n_tx"]].tolist() == [1, 1, 1, 3]
    assert c.loc["1-34", "labeled_share"] == pytest.approx(2 / 3)
    assert c.loc["1-34", "illicit_share_of_known"] == pytest.approx(0.5)
    assert c.loc["42", "labeled_share"] == 0 and pd.isna(c.loc["42", "illicit_share_of_known"])  # no known labels -> NA
    assert pd.isna(c.loc["43-49", "labeled_share"])  # empty period -> NA, not an error


def test_missing_files_stop_early_but_write_report(tmp_path):
    ex, _ = make_tree(tmp_path)
    (ex / "graph" / "step_07.npz").unlink()
    res = run(tmp_path)
    assert not res["passed"]
    assert "required Exp6 export + Exp7 output files present" in hard_failed(res)
    assert res["zip"].exists()
    assert not (tmp_path / "out" / "label_counts_by_period.csv").exists()  # stopped before the label step


def test_all_good(tmp_path, monkeypatch):
    make_tree(tmp_path)
    monkeypatch.setattr(sd, "environment_info", lambda: {"packages": {p: "1" for p in sd.HARD_PACKAGES + sd.SOFT_PACKAGES}})
    res = run(tmp_path)
    assert res["passed"], hard_failed(res)
    assert res["zip"].exists()
    audit = json.loads((tmp_path / "out" / "input_audit.json").read_text())
    assert audit["exp7_locked_protocol"] == {"config": "F3"}
    assert audit["exp7_candidate_networks"]["n_unique_ids"] == 2


def test_changed_export_file_is_detected(tmp_path):
    ex, _ = make_tree(tmp_path)
    (ex / "manifest.json").write_bytes(b"changed and longer")
    assert "export files unchanged since Exp7 audit (sizes)" in hard_failed(run(tmp_path))


def test_failed_exp7_audit_is_detected(tmp_path):
    _, e7 = make_tree(tmp_path)
    with zipfile.ZipFile(e7 / "A_audit" / "phase07_A_export_audit.zip", "w") as z:
        z.writestr("audit.json", json.dumps({"passed": False, "checks": [{"passed": False}], "sizes": {}}))
    assert "stored Exp7 export audit passed" in hard_failed(run(tmp_path))


def test_wrong_label_counts_are_detected(tmp_path):
    make_tree(tmp_path)
    res = sd.run_phase_a(tmp_path, tmp_path / "out", partition_fn=fake_partition(SAME),
                         expected_illicit={**EXP_ILLICIT, "35-41": 99}, expected_totals=EXP_TOTALS)
    assert "illicit counts per period match known values" in hard_failed(res)


def test_leiden_hard_vs_soft_mismatch(tmp_path):
    make_tree(tmp_path)
    soft = {**SAME, 35: {**SAME[35], "n_communities": 99}}       # igraph-dependent -> soft
    res = run(tmp_path, soft)
    assert "Leiden: projection (n_tx, n_edges, hubs skipped) reproduced" not in hard_failed(res)
    c = res["checks"].set_index("check")
    assert not c.loc["Leiden: communities (count, largest, singletons) reproduced", "passed"]
    assert "Leiden: communities (count, largest, singletons) reproduced" not in hard_failed(res)  # soft only
    hard = {**SAME, 36: {**SAME[36], "n_edges": 1}}               # projection differs -> hard failure
    assert "Leiden: projection (n_tx, n_edges, hubs skipped) reproduced" in hard_failed(run(tmp_path, hard))


def test_leiden_steps_subset(tmp_path):
    ex, e7 = make_tree(tmp_path)
    lr = sd.leiden_reproduction(ex, e7, fake_partition(SAME), steps=[36])
    assert set(lr.step) == {36} and lr.match.all()
