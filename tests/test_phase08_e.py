"""Tests for Experiment 8 phase E (budget evaluation, lock order). Tiny synthetic tree; no real data."""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("xgboost")

from fingraph import subgraph_data as sd  # noqa: E402
from fingraph import subgraph_evaluation as ev  # noqa: E402
from fingraph import subgraph_features as sf  # noqa: E402
from fingraph import subgraph_final as fin  # noqa: E402


# ----------------------------------------------------------------------------- pure functions

def test_review_takes_whole_groups_then_truncates_and_never_repeats_tx():
    ordered = {"a": np.array([5, 4, 3]), "b": np.array([9, 8]), "c": np.array([1, 2, 7])}
    r = ev.review_from_groups(["b", "a", "c"], ordered, 4)
    assert r.tx_global.tolist() == [9, 8, 5, 4] and r.network_id.tolist() == ["b", "b", "a", "a"]
    assert r["rank"].tolist() == [1, 2, 3, 4]
    assert len(ev.review_from_groups(["b", "a", "c"], ordered, 100)) == 8       # budget larger than the pool
    assert ev.review_from_groups(["b"], ordered, 100).tx_global.is_unique


def test_ordered_members_by_logit_with_tx_tiebreak():
    mem = pd.DataFrame({"network_id": ["g"] * 4, "step": 1, "tx_global": [4, 3, 2, 1]})
    sc = pd.DataFrame({"tx_global": [1, 2, 3, 4], "step": 1, "logit": [0.5, 2.0, 2.0, -1.0]})
    assert ev.ordered_members(mem, sc)["g"].tolist() == [2, 3, 1, 4]            # tie 2 vs 3 -> smaller tx first


def test_count_review_unknown_is_not_licit_and_missing_label_fails():
    y = pd.Series({1: 1, 2: 0, 3: -1, 4: -1})
    c = ev.count_review([1, 2, 3, 4], y)
    assert (c["n_illicit"], c["n_licit"], c["n_unknown"], c["actual_budget"]) == (1, 1, 2, 4)
    with pytest.raises(AssertionError):
        ev.count_review([1, 99], y)


def test_budget_rows_handles_no_known_labels_as_na():
    row = ev.budget_rows("m", "42", 10, {"actual_budget": 10, "n_illicit": 0, "n_licit": 0, "n_unknown": 10}, {"illicit": 5, "n_tx": 100})
    assert np.isnan(row["precision_known"]) and row["recall_known"] == 0 and row["known_illicit_fraction_all"] == 0


def test_extra_unique_illicit():
    y = pd.Series({1: 1, 2: 1, 3: 1, 4: 0, 5: -1})
    assert ev.extra_unique_illicit(pd.Series([1, 2, 4, 5]), pd.Series([2, 3]), y) == {"only_a": 1, "only_b": 1, "both": 1}


def test_proxy_view_is_descriptive_and_reports_rank_of_each_positive():
    sc = pd.DataFrame({"network_id": list("abcd"), "step": [42, 42, 43, 43], "n_tx": [5, 5, 5, 5],
                       **{m: v for m in ev.GROUP_MODELS for v in [[0.9, 0.1, 0.5, 0.2]]}})
    tg = pd.DataFrame({"network_id": list("abcd"), "status": ["positive", "negative", "positive", "insufficient"],
                       "proxy_y": [1.0, 0.0, 1.0, np.nan]})
    m, r = ev.proxy_test_view(sc, tg)
    row = m[(m.period == "43-49") & (m.model == "S0")].iloc[0]
    assert (row.n_pos, row.n_neg) == (1, 0) and np.isnan(row.AP) and "too few" in row.note   # one class only -> NA
    ranks = r[(r.period == "42-49") & (r.model == "S0")].sort_values("network_id")
    assert ranks.rank_among_all_groups.tolist() == [1, 2] and set(ranks.n_groups) == {4}


# ----------------------------------------------------------------------------- end to end

def build_e_tree(tmp_path):
    out, ex = tmp_path / "out", sd.export_root(tmp_path)
    out.mkdir()
    (ex / "RATH-Temporal").mkdir(parents=True)
    (ex / "graph").mkdir(parents=True)
    rng = np.random.RandomState(0)
    gf, tg_tr, tg_va, tg_te, mem, nodes, edges, scores, labels, tx = [], [], [], [], [], [], [], [], [], 0

    def add_group(gid, step, split, y_signal, tx_label, logit_shift):
        nonlocal tx
        row = {"network_id": gid, "step": step, "split": split, "n_tx": 4, "n_addr": 5 + rng.randint(0, 3)}
        row.update({f: rng.rand() + 2.0 * y_signal for f in sf.ALL_FEATURES if f not in row})
        row["has_addr"] = 1.0
        gf.append(row)
        ids = list(range(tx, tx + 4))
        tx += 4
        for j, t in enumerate(ids):
            mem.append({"network_id": gid, "step": step, "tx_global": t})
            nodes.append({"network_id": gid, "step": step, "tx_global": t, **{f: rng.rand() + y_signal for f in sf.NODE_FEATURES}})
            scores.append({"tx_global": t, "step": step, "logit": logit_shift + 0.01 * j})
            labels.append({"tx_global": t, "step": step, "y": tx_label})
            if j < 3:
                edges.append({"network_id": gid, "step": step, "src_tx": t, "dst_tx": t + 1})

    for step in range(1, 42):
        for k in (0, 1):
            gid = f"L{step:02d}_{k}"
            add_group(gid, step, "train" if step <= 34 else "val", k, k, 2.0 * k)
            (tg_tr if step <= 34 else tg_va).append({"network_id": gid, "step": step, "proxy_y": float(k)})
    for step in range(42, 50):                       # test groups (all 8 test steps exist, like the real export): k=0 all illicit (high logits), k=1 licit, k=2 unknown
        for k, (lab, shift, py) in enumerate([(1, 3.0, 1.0), (0, 0.0, 0.0), (-1, 1.0, np.nan)]):
            gid = f"L{step:02d}_{k}"
            add_group(gid, step, "test", 1.0 if py == 1.0 else 0.0, lab, shift + 0.001 * step)   # distinct scores, no ties
            tg_te.append({"network_id": gid, "step": step, "proxy_y": py, "status": "positive" if py == 1.0 else "x"})
    pd.DataFrame(gf).to_csv(out / "group_features.csv", index=False)
    for name, d in (("train", tg_tr), ("val", tg_va), ("test", tg_te)):
        pd.DataFrame(d).to_csv(out / f"proxy_targets_{name}.csv", index=False)
    pd.DataFrame(mem).to_csv(out / "members.csv", index=False)
    pd.DataFrame(nodes).to_csv(out / "node_features.csv", index=False)
    pd.DataFrame(edges).to_csv(out / "group_tt_edges.csv", index=False)
    pd.DataFrame(gf)[["network_id", "step", "split", "n_tx"]].to_csv(out / "candidates.csv", index=False)
    (out / "c2_config.json").write_text("{}")
    (out / "proxy_rule_locked.json").write_text(json.dumps({"rule_name": "toy"}))
    pd.DataFrame(scores).to_csv(ex / "RATH-Temporal" / "all_scores.csv", index=False)
    pd.DataFrame(labels).to_csv(ex / "graph" / "labels_evaluation_only.csv", index=False)
    return out


def test_phase_e_toy_end_to_end(tmp_path, monkeypatch):
    out = build_e_tree(tmp_path)
    monkeypatch.setattr(fin, "BUDGETS", (8,))
    e_dir, seen = out / "E_final", {}
    real = fin.load_labels

    def spy(root):                                           # what exists on disk when labels are first read?
        seen["lock"] = (e_dir / "locked_protocol.json").exists()
        seen["scores"] = (e_dir / "test_group_scores.csv").exists()
        seen["budget"] = (e_dir / "budget_metrics.csv").exists()
        return real(root)
    monkeypatch.setattr(fin, "load_labels", spy)

    res = fin.run_phase_e(tmp_path, out, seeds=(1, 2), n_random=5, log=None)
    assert seen == {"lock": True, "scores": True, "budget": False}      # lock + frozen scores precede any label
    lock = json.loads((e_dir / "locked_protocol.json").read_text())
    assert lock["test_labels_read_before_lock"] is False and lock["training_groups"]["n_pos"] == 41

    b = res["budget"].set_index(["method", "period", "budget"])
    assert b.loc[("groups_S0", "42-49", 8), "n_illicit"] == 8           # two all-illicit groups come first
    assert b.loc[("score_only_global", "42-49", 8), "n_illicit"] == 8
    assert b.loc[("random_tx_expected", "42-49", 8), "n_illicit"] == pytest.approx(8 * 32 / 96)
    s = b.loc[("groups_S0", "42", 8)]                                   # one illicit group, then the elevated UNKNOWN group
    assert (s.n_illicit, s.n_licit, s.n_unknown) == (4, 0, 4)           # unknown is not licit and not a miss
    assert b.loc[("groups_S0", "42-49", 8), "recall_known"] == pytest.approx(8 / 32)
    assert not res["checks"][res["checks"].severity == "hard"].passed.eq(False).any()

    r = res["proxy_ranks"]
    assert sorted(r[(r.period == "42-49") & (r.model == "S0")].rank_among_all_groups) == list(range(1, 9))
    for f in ("budget_metrics.csv", "extra_unique_illicit.csv", "test_proxy_metrics.csv", "test_proxy_ranks.csv",
              "ranked_review_transactions.csv", "final_summary.json", "phase08_E_final_results.zip"):
        assert (e_dir / f).exists(), f
    rv = pd.read_csv(e_dir / "ranked_review_transactions.csv")
    assert not rv.duplicated(["method", "period", "budget", "tx_global"]).any()    # unique TX inside every review

    with pytest.raises(FileExistsError):                                 # the final evaluation is not repeated
        fin.run_phase_e(tmp_path, out, seeds=(1, 2), n_random=5, log=None)
