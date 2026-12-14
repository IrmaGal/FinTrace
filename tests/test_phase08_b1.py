"""Tests for Experiment 8 phase B1 (candidate groups). A fake Leiden function stands in for igraph."""
import json

import numpy as np
import pandas as pd
import pytest

from fingraph import subgraph_candidates as sc
from fingraph import subgraph_data as sd

SETTINGS = {"hub_cap": 30, "resolution": 1.0, "leiden_seed": 42}


def fake_partition(sizes_by_step):
    """Partition whose community sizes are given per step; tx ids are step*1000 + k."""
    def fn(exports, step, hub_cap, resolution, seed):
        assert (hub_cap, resolution, seed) == (30, 1.0, 42)
        sizes = sizes_by_step[step]
        memb = np.repeat(np.arange(len(sizes)), sizes)
        return {"tx": step * 1000 + np.arange(len(memb)), "membership": memb, "stats": {}}
    return fn


SIZES = {1: [1, 2, 3, 100, 101], 35: [1, 1, 5], 42: [4, 150]}


def test_split_and_size_class():
    assert [sc.split_of_step(s) for s in (1, 34, 35, 41, 42, 49)] == ["train", "train", "val", "val", "test", "test"]
    assert [sc.size_class(n) for n in (1, 2, 3, 100, 101)] == ["singleton", "pair", "eligible", "eligible", "oversized"]


def test_build_candidates_classes_and_members():
    res = sc.build_candidates(None, SETTINGS, steps=[1, 35, 42], partition_fn=fake_partition(SIZES))
    c = res["candidates"].set_index("network_id")
    assert c.loc["L01_3", "size_class"] == "eligible" and c.loc["L01_4", "size_class"] == "oversized"
    assert c.loc["L35_0", "split"] == "val" and c.loc["L42_1", "split"] == "test"
    # members only for communities with >= 3 TX; singletons and pairs are counted but not listed
    m = res["members"]
    assert set(m.network_id) == {"L01_2", "L01_3", "L01_4", "L35_2", "L42_0", "L42_1"}
    assert len(m) == 3 + 100 + 101 + 5 + 4 + 150
    st = res["step_stats"].set_index("step")
    assert st.loc[1, ["n_singletons", "n_pairs", "n_eligible", "n_oversized", "largest"]].tolist() == [1, 1, 2, 1, 101]
    assert st.loc[1, "tx_in_oversized"] == 101 and st.loc[1, "n_tx"] == 207
    assert st.loc[1, "share_tx_eligible"] == pytest.approx(103 / 207)


def test_size_distribution_counts_every_community_once():
    res = sc.build_candidates(None, SETTINGS, steps=[1, 35, 42], partition_fn=fake_partition(SIZES))
    d = sc.size_distribution(res["candidates"])
    assert d.groupby("split").n_communities.sum().to_dict() == {"train": 5, "val": 3, "test": 2}
    assert d.groupby("split").n_tx.sum().to_dict() == {"train": 207, "val": 7, "test": 154}
    row = d[(d.split == "train") & (d.size_bin == "101-200")].iloc[0]
    assert (row.n_communities, row.n_tx) == (1, 101)


def test_consistency_checks_pass_and_catch_duplicates():
    res = sc.build_candidates(None, SETTINGS, steps=[1, 35, 42], partition_fn=fake_partition(SIZES))
    ok = sc.consistency_checks(res, None, full_run=False)
    assert ok.passed.all()
    res["members"] = pd.concat([res["members"], res["members"].head(1)], ignore_index=True)  # same TX twice
    assert not sc.consistency_checks(res, None, full_run=False).passed.all()
    assert not sc.consistency_checks(res, None, full_run=True).passed.all()  # 3 steps are not all 49


def test_run_phase_b1_writes_files_and_never_reads_labels(tmp_path, monkeypatch):
    e7 = sd.exp7_root(tmp_path)
    (e7 / "B_baselines").mkdir(parents=True)
    (e7 / "B_baselines" / "config.json").write_text(json.dumps(SETTINGS | {"extra": 1}))
    monkeypatch.setattr(sd, "load_labels", lambda *a, **k: pytest.fail("labels must not be read in B1"))
    res = sc.run_phase_b1(tmp_path, tmp_path / "out", steps=[1, 35, 42], partition_fn=fake_partition(SIZES), log=None)
    assert res["passed"]
    for f in ("candidates.csv", "members.csv", "size_stats_by_step.csv", "size_distribution.csv",
              "oversized_communities.csv", "checks_b1.csv", "b1_config.json", "phase08_B1_candidates.zip"):
        assert (tmp_path / "out" / f).exists(), f
    assert json.loads((tmp_path / "out" / "b1_config.json").read_text())["labels_read"] is False
    assert list(res["oversized"].network_id) == ["L42_1", "L01_4"]  # largest first
