"""Tests for Experiment 8 phase B2 (address overlap, near duplicates, proxy labels, lock, test count)."""
import json

import numpy as np
import pandas as pd
import pytest

from fingraph import subgraph_audit as sa
from fingraph import subgraph_data as sd
from fingraph import subgraph_proxy as sp

STRICT = sp.rule_by_name("K5_c50_I2_r30")
LENIENT = sp.rule_by_name("K3_c25_I1_r20")


def counts(rows):
    return pd.DataFrame(rows, columns=["I", "L", "U"])


# ----------------------------------------------------------------------------- proxy rule

def test_rule_examples_from_handoff():
    d = sp.apply_rule(counts([(3, 5, 4),     # N=12: r=3/8, c=8/12 -> positive
                              (0, 2, 10),    # almost nothing known -> insufficient, NOT negative
                              (0, 0, 7),     # all unknown -> insufficient, r is NA (no crash)
                              (0, 6, 0),     # enough known, no illicit -> negative
                              (1, 9, 0),     # enough known but only 1 illicit -> mixed under I>=2
                              (0, 0, 0)]), STRICT)
    assert list(d.status) == ["positive", "insufficient", "insufficient", "negative", "mixed", "insufficient"]
    assert d.proxy_y.tolist()[:1] == [1.0] and d.proxy_y.tolist()[3] == 0.0
    assert d.proxy_y.isna().tolist() == [False, True, True, False, True, True]
    assert pd.isna(d.r.iloc[2]) and pd.isna(d.c.iloc[5])


def test_rule_boundaries_are_inclusive():
    # K == 5, c == 0.5 (N=10), I == 2, r == 0.4 >= 0.3 -> positive; one TX fewer known -> insufficient
    assert sp.apply_rule(counts([(2, 3, 5)]), STRICT).status.iloc[0] == "positive"
    assert sp.apply_rule(counts([(2, 2, 6)]), STRICT).status.iloc[0] == "insufficient"
    # r exactly at the threshold: I=3, K=10 -> 0.3
    assert sp.apply_rule(counts([(3, 7, 0)]), STRICT).status.iloc[0] == "positive"
    assert sp.apply_rule(counts([(2, 8, 0)]), STRICT).status.iloc[0] == "mixed"   # r=0.2 < 0.3


def test_lenient_rule_accepts_single_illicit():
    assert sp.apply_rule(counts([(1, 4, 0)]), LENIENT).status.iloc[0] == "positive"   # K=5, r=0.2


def test_grid_names_unique_and_lookup():
    names = [r.name for r in sp.rule_grid()]
    assert len(names) == len(set(names)) == 16
    assert sp.rule_by_name("K3_c25_I1_r20").i_min == 1 and sp.LENIENT_RULE in names


def test_band_of():
    assert [sp.band_of(n) for n in (3, 100, 101, 500, 501, 700)] == ["3-100", "3-100", "101-500", "101-500", "501+", "501+"]


# ----------------------------------------------------------------------------- selection / go-no-go

def summary_with(**rules):
    """rules: name -> (train_pos, train_neg, val_pos, val_neg); all other rules get zeros."""
    rows = {r.name: dict(train_positive=0, train_negative=0, val_positive=0, val_negative=0) for r in sp.rule_grid()}
    for name, (a, b, c, d) in rules.items():
        rows[name] = dict(train_positive=a, train_negative=b, val_positive=c, val_negative=d)
    df = pd.DataFrame(rows).T
    for sp_ in ("train", "val"):
        for st in ("mixed", "insufficient"):
            df[f"{sp_}_{st}"] = 0
    return df


def test_select_strictest_rule_meeting_thresholds():
    s = summary_with(**{"K3_c25_I1_r20": (50, 50, 20, 20), "K3_c50_I2_r30": (40, 40, 12, 12),
                        "K5_c50_I2_r30": (5, 50, 2, 20)})        # strictest has too few positives
    assert sp.select_rule(s) == "K3_c50_I2_r30"                    # c=0.5 beats c=0.25; K5 rule fails the minimum
    assert sp.select_rule(summary_with()) is None


def test_go_no_go_three_outcomes():
    go = sp.go_no_go(summary_with(**{"K3_c25_I1_r20": (50, 50, 20, 20)}), "K3_c25_I1_r20")
    assert go["decision"] == "GO"
    red = sp.go_no_go(summary_with(**{"K3_c25_I1_r20": (12, 30, 4, 9)}), None)
    assert red["decision"] == "REDUCED"
    assert sp.go_no_go(summary_with(**{"K3_c25_I1_r20": (3, 30, 1, 9)}), None)["decision"] == "NO-GO"


def test_rule_table_and_summary_counts():
    c = pd.DataFrame({"network_id": list("abcd"), "split": ["train", "train", "val", "val"], "n_tx": [5, 150, 5, 800],
                      "I": [2, 0, 2, 0], "L": [3, 6, 3, 6], "U": [0, 0, 0, 0]})
    t = sp.rule_table(c, [STRICT])
    assert t.positive.sum() == 2 and t.negative.sum() == 2
    assert set(t.size_band) == {"3-100", "101-500", "501+"}
    s = sp.rule_summary(t)
    assert s.loc[STRICT.name, ["train_positive", "train_negative", "val_positive", "val_negative"]].tolist() == [1, 1, 1, 1]


def test_confound_check_flags_size_only_separation():
    c = pd.DataFrame({"network_id": [f"g{i}" for i in range(8)], "split": ["train"] * 4 + ["val"] * 4,
                      "step": [1, 2, 3, 4, 35, 36, 37, 38], "n_tx": [5, 6, 50, 60, 5, 6, 50, 60],
                      "I": [3, 3, 0, 0, 3, 3, 0, 0], "L": [4, 4, 8, 8, 4, 4, 8, 8], "U": [0] * 8})
    a = pd.DataFrame({"network_id": c.network_id, "n_addr": 1})
    r = sp.confound_check(c, LENIENT, a)["auc"].set_index(["split", "feature"])
    assert r.loc[("train", "n_tx"), "auc"] == 0.0            # positives are the SMALL groups -> AUC 0 (perfectly separated)
    assert r.loc[("train", "n_addr"), "auc"] == 0.5          # constant feature carries no information


def test_group_label_counts_unknown_not_licit_and_no_other_splits():
    cand = pd.DataFrame({"network_id": ["a", "b"], "step": [1, 42], "split": ["train", "test"], "n_tx": [3, 3]})
    mem = pd.DataFrame({"network_id": ["a"] * 3 + ["b"] * 3, "step": [1] * 3 + [42] * 3, "tx_global": range(6)})
    lab = pd.DataFrame({"tx_global": range(6), "step": [1] * 3 + [42] * 3, "y": [1, 0, -1, 1, 1, 1]})
    c = sp.group_label_counts(mem, lab, cand, ("train",))
    assert c.network_id.tolist() == ["a"] and c.loc[0, ["I", "L", "U"]].tolist() == [1, 1, 1]


# ----------------------------------------------------------------------------- addresses / duplicates

def write_step(root, step, tx, addr, inp, out):
    d = root / "graph"
    d.mkdir(parents=True, exist_ok=True)
    arr = lambda a: np.array(a, dtype=np.int64).reshape(2, -1)
    np.savez(d / f"step_{step:02d}.npz", tx_global=np.array(tx), addr_global=np.array(addr, dtype=np.int64),
             tt=arr([[], []]), inp=arr(inp), out=arr(out))


def test_group_addresses_uses_input_and_output(tmp_path):
    # step 1: TX 0,1,2 in group g1; address 100 -> TX0 (input), TX2 -> address 101 (output); TX 5 is in no group
    write_step(tmp_path, 1, [0, 1, 2, 5], [100, 101, 102], inp=[[0, 2], [0, 3]], out=[[2], [1]])
    mem = pd.DataFrame({"network_id": ["g1"] * 3, "step": 1, "tx_global": [0, 1, 2]})
    ga = sa.group_addresses(tmp_path, mem)
    assert sorted(ga.addr_global) == [100, 101]              # address 102 (touches only TX 5) is excluded


def test_overlap_and_near_duplicates():
    ga = pd.DataFrame({"network_id": ["a"] * 5 + ["b"] * 5 + ["c"] * 2 + ["d"] * 2,
                       "addr_global": [1, 2, 3, 4, 5, 1, 2, 3, 4, 6, 1, 90, 91, 92]})
    cand = pd.DataFrame({"network_id": list("abcd"), "step": [1, 2, 36, 43], "split": ["train", "train", "val", "test"]})
    ov = sa.address_overlap(ga, cand).set_index(["later_split", "earlier_split"])
    assert ov.loc[("val", "train"), "n_shared"] == 1 and ov.loc[("val", "train"), "share_of_later"] == 0.5
    assert ov.loc[("test", "train+val"), "n_shared"] == 0
    pairs = sa.near_duplicate_pairs(ga, cand)                # a,b: 4 shared / 6 union = 0.667 < 0.8 -> none
    assert pairs.empty
    pairs = sa.near_duplicate_pairs(ga, cand, threshold=0.6)
    assert pairs.iloc[0][["group_a", "group_b"]].tolist() == ["a", "b"] and bool(pairs.iloc[0].same_split)
    assert sa.duplicate_group_ids(pairs, cand) == ["b"]      # the later group of the pair is dropped


# ----------------------------------------------------------------------------- end to end (tiny tree)

def build_tree(tmp_path):
    ex = sd.export_root(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    # groups: (id, step, split, tx ids). 3 TX each.
    spec = [("A", 1, "train", [0, 1, 2]), ("B", 1, "train", [3, 4, 5]),
            ("C", 35, "val", [10, 11, 12]), ("D", 35, "val", [13, 14, 15]),
            ("E", 42, "test", [20, 21, 22]), ("F", 43, "test", [30, 31, 32])]
    y = {0: 1, 1: 1, 2: 0, 3: 0, 4: 0, 5: 0, 10: 1, 11: 1, 12: 0, 13: 0, 14: 0, 15: 0,
         20: 1, 21: 1, 22: 1, 30: -1, 31: -1, 32: -1}
    for step in (1, 35, 42, 43):
        tx = sorted(t for _, s, _, ts in spec if s == step for t in ts)
        # every TX is an input of its own address (address id = 1000 + tx) -> groups share no addresses
        write_step(ex, step, tx, [1000 + t for t in tx], inp=[list(range(len(tx))), list(range(len(tx)))], out=[[], []])
    pd.DataFrame([(g, s, sp_, len(t), "eligible") for g, s, sp_, t in spec],
                 columns=["network_id", "step", "split", "n_tx", "size_class"]).to_csv(out / "candidates.csv", index=False)
    pd.DataFrame([(g, s, t) for g, s, _, ts in spec for t in ts], columns=["network_id", "step", "tx_global"]).to_csv(
        out / "members.csv", index=False)
    pd.DataFrame([(t, next(s for _, s, _, ts in spec if t in ts), v) for t, v in y.items()],
                 columns=["tx_global", "step", "y"]).to_csv(ex / "graph" / "labels_evaluation_only.csv", index=False)
    return out


def test_stage1_selects_rule_and_never_loads_test_labels(tmp_path):
    out = build_tree(tmp_path)
    res = sp.run_b2_analysis(tmp_path, out, min_train=1, min_val=1)
    assert res["selection"]["selected_rule"] == "K3_c50_I2_r30"   # strictest rule that still has 1 pos + 1 neg
    assert res["selection"]["decision"] == "GO" and res["selection"]["test_labels_read"] is False
    tv = pd.read_csv(out / "group_label_counts_trainval.csv")
    assert set(tv.split) == {"train", "val"}
    assert not (out / "proxy_targets_test.csv").exists() and not (out / "proxy_rule_locked.json").exists()
    assert res["zip"].exists()


def test_stage2_locks_before_reading_test_and_counts_once(tmp_path, monkeypatch):
    out = build_tree(tmp_path)
    sp.run_b2_analysis(tmp_path, out, min_train=1, min_val=1)
    real, seen = sp.load_labels, {}

    def spy(root):
        seen["locked_before_read"] = (out / "proxy_rule_locked.json").exists()
        return real(root)
    monkeypatch.setattr(sp, "load_labels", spy)
    res = sp.run_b2_lock_and_test(tmp_path, out)
    assert seen["locked_before_read"] is True
    s = res["test_summary"].set_index(["period", "size_band"])
    assert s.loc[("42", "all"), "positive"] == 1                  # E: three illicit -> positive
    assert s.loc[("43-49", "all"), "insufficient"] == 1           # F: all unknown -> insufficient, not negative
    assert s.loc[("43-49", "all"), "negative"] == 0
    lock = json.loads((out / "proxy_rule_locked.json").read_text())
    assert lock["rule_name"] == "K3_c50_I2_r30" and lock["test_labels_read_before_lock"] is False
    with pytest.raises(FileExistsError):                          # the test split is counted exactly once
        sp.run_b2_lock_and_test(tmp_path, out)


def test_stage2_refuses_without_a_selected_rule(tmp_path):
    out = build_tree(tmp_path)
    sp.run_b2_analysis(tmp_path, out, min_train=99, min_val=99)   # impossible thresholds -> no rule
    with pytest.raises(RuntimeError):
        sp.run_b2_lock_and_test(tmp_path, out)
    assert not (out / "proxy_rule_locked.json").exists() and not (out / "proxy_targets_test.csv").exists()
