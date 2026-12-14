"""Experiment 8, phase B2 (part 2): proxy labels for candidate groups, rule selection, go/no-go, test count.

Labels are only used to build PROXY labels of groups (a stand-in for "this group is rich in known illicit TX",
not a legal label). Protocol:

  stage 1 (`run_b2_analysis`)       labels of steps 1-41 only (test labels never loaded). Grid of rules, a rule is
                                    selected by a criterion fixed in code, confound checks, preliminary go/no-go.
  stage 2 (`run_b2_lock_and_test`)  writes the lock file FIRST, then counts the test split ONCE. The rule cannot
                                    change afterwards (re-running refuses to count test twice).

Groups with status mixed / insufficient are never forced into a negative class. Unknown is not licit.
"""

from __future__ import annotations

import itertools
import json
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .network_data import load_labels, sha256
from .subgraph_audit import (address_counts, address_overlap, duplicate_group_ids, group_addresses,
                             near_duplicate_pairs)
from .subgraph_data import export_root

STATUSES = ("positive", "negative", "mixed", "insufficient")
BANDS = (("3-100", 3, 100), ("101-500", 101, 500), ("501+", 501, None))
MIN_TRAIN_PER_CLASS, MIN_VAL_PER_CLASS = 30, 10     # GO criterion (guideline from handoff 8, not a statistic)
REDUCED_TRAIN, REDUCED_VAL = 10, 3                  # below GO but still some signal -> reduced scope
LENIENT_RULE = "K3_c25_I1_r20"


def band_of(n: int) -> str:
    for name, lo, hi in BANDS:
        if n >= lo and (hi is None or n <= hi):
            return name
    return "<3"


# ----------------------------------------------------------------------------- rules

@dataclass(frozen=True)
class ProxyRule:
    k_min: int       # known labels (illicit + licit) needed
    c_min: float     # known share of all TX in the group
    i_min: int       # illicit TX needed for a positive group
    r_min: float     # illicit share among known TX needed for a positive group

    @property
    def name(self) -> str:
        return f"K{self.k_min}_c{round(self.c_min * 100)}_I{self.i_min}_r{round(self.r_min * 100)}"


def rule_grid() -> list:
    """Handoff 8 grid: K in {3,5}, c in {0.25,0.5}, r in {0.2,0.3}, plus I_min in {1,2}."""
    return [ProxyRule(k, c, i, r) for k, c, i, r in itertools.product((3, 5), (0.25, 0.5), (1, 2), (0.2, 0.3))]


def rule_by_name(name: str) -> ProxyRule:
    return next(r for r in rule_grid() if r.name == name)


def apply_rule(counts: pd.DataFrame, rule: ProxyRule) -> pd.DataFrame:
    """counts needs columns I, L, U. Adds K, c, r, status, proxy_y (1 positive, 0 negative, NaN otherwise)."""
    I, L, U = counts["I"].to_numpy(), counts["L"].to_numpy(), counts["U"].to_numpy()
    K, N = I + L, I + L + U
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(N > 0, K / N, np.nan)
        r = np.where(K > 0, I / K, np.nan)          # NA when nothing is known
    enough = (K >= rule.k_min) & (np.nan_to_num(c) >= rule.c_min)
    pos = enough & (I >= rule.i_min) & (np.nan_to_num(r) >= rule.r_min)
    neg = enough & (I == 0)
    mixed = enough & ~pos & ~neg
    status = np.select([pos, neg, mixed], ["positive", "negative", "mixed"], default="insufficient")
    out = counts.copy()
    out["K"], out["c"], out["r"], out["status"] = K, c, r, status
    out["proxy_y"] = np.select([pos, neg], [1.0, 0.0], default=np.nan)
    return out


def group_label_counts(members: pd.DataFrame, labels: pd.DataFrame, candidates: pd.DataFrame, splits) -> pd.DataFrame:
    """I / L / U per group for the given splits only. y: 1 illicit, 0 licit, -1 unknown."""
    cand = candidates[candidates.split.isin(list(splits))]
    m = members[members.network_id.isin(cand.network_id)].merge(
        labels[["tx_global", "y"]], on="tx_global", how="left", validate="many_to_one")
    assert m.y.notna().all(), "member TX without a label row"
    g = m.groupby("network_id").y
    counts = pd.DataFrame({"I": g.apply(lambda y: int((y == 1).sum())), "L": g.apply(lambda y: int((y == 0).sum())),
                           "U": g.apply(lambda y: int((y == -1).sum()))}).reset_index()
    return cand[["network_id", "step", "split", "n_tx"]].merge(counts, on="network_id", how="left").fillna(
        {"I": 0, "L": 0, "U": 0}).astype({"I": int, "L": int, "U": int})


# ----------------------------------------------------------------------------- tables / selection

def rule_table(counts: pd.DataFrame, rules=None) -> pd.DataFrame:
    """rule x split x size band: number of groups per status."""
    band = counts.n_tx.map(band_of)
    parts = []
    for rule in (rules or rule_grid()):
        d = pd.DataFrame({"split": counts.split, "size_band": band, "status": apply_rule(counts, rule).status})
        t = d.groupby(["split", "size_band", "status"]).size().unstack("status", fill_value=0)
        for s in STATUSES:
            if s not in t:
                t[s] = 0
        t = t[list(STATUSES)].reset_index()
        t.insert(0, "rule", rule.name)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def rule_summary(table: pd.DataFrame) -> pd.DataFrame:
    """One row per rule: <split>_<status> counts summed over size bands."""
    w = table.groupby(["rule", "split"])[list(STATUSES)].sum().unstack("split", fill_value=0)
    w.columns = [f"{split}_{status}" for status, split in w.columns]
    for sp, st in itertools.product(("train", "val"), STATUSES):
        if f"{sp}_{st}" not in w:
            w[f"{sp}_{st}"] = 0
    return w[[f"{sp}_{st}" for sp in ("train", "val") for st in STATUSES]]


def select_rule(summary: pd.DataFrame, min_train: int = MIN_TRAIN_PER_CLASS, min_val: int = MIN_VAL_PER_CLASS):
    """Criterion fixed BEFORE looking at results: the strictest rule (c_min, k_min, i_min, r_min, in this order,
    larger = stricter) that still gives >= min_train positives AND negatives in train and >= min_val in val.
    Returns the rule name or None. Test results are never part of this."""
    for rule in sorted(rule_grid(), key=lambda r: (r.c_min, r.k_min, r.i_min, r.r_min), reverse=True):
        s = summary.loc[rule.name]
        if (s.train_positive >= min_train and s.train_negative >= min_train
                and s.val_positive >= min_val and s.val_negative >= min_val):
            return rule.name
    return None


def go_no_go(summary: pd.DataFrame, selected, min_train: int = MIN_TRAIN_PER_CLASS, min_val: int = MIN_VAL_PER_CLASS) -> dict:
    """GO: some rule meets the thresholds. REDUCED: only the most lenient rule has >= REDUCED_* per class.
    NO-GO: otherwise. These are guidelines, not statistical guarantees."""
    lenient = summary.loc[LENIENT_RULE]
    if selected is not None:
        decision = "GO"
    elif (lenient.train_positive >= REDUCED_TRAIN and lenient.train_negative >= REDUCED_TRAIN
          and lenient.val_positive >= REDUCED_VAL and lenient.val_negative >= REDUCED_VAL):
        decision = "REDUCED"
    else:
        decision = "NO-GO"
    return {"decision": decision, "selected_rule": selected, "lenient_rule": LENIENT_RULE,
            "lenient_counts": {k: int(v) for k, v in lenient.items()},
            "thresholds": {"min_train_per_class": min_train, "min_val_per_class": min_val,
                           "reduced_train": REDUCED_TRAIN, "reduced_val": REDUCED_VAL}}


def confound_check(counts: pd.DataFrame, rule: ProxyRule, addr_counts: pd.DataFrame) -> dict:
    """Does a trivial feature alone separate positive from negative groups? AUC far from 0.5 = warning."""
    from sklearn.metrics import roc_auc_score
    d = apply_rule(counts, rule).merge(addr_counts, on="network_id", how="left")
    d = d[d.status.isin(["positive", "negative"])]
    rows = []
    for split in ("train", "val"):
        s = d[d.split == split]
        for feat in ("n_tx", "n_addr", "step"):
            ok = s.proxy_y.nunique() == 2
            rows.append({"split": split, "feature": feat, "n_pos": int((s.proxy_y == 1).sum()),
                         "n_neg": int((s.proxy_y == 0).sum()),
                         "auc": float(roc_auc_score(s.proxy_y, s[feat])) if ok else float("nan")})
    by_band = d.assign(size_band=d.n_tx.map(band_of)).groupby(["split", "size_band"]).proxy_y.agg(
        n_groups="size", positive_rate="mean").reset_index()
    return {"auc": pd.DataFrame(rows), "positive_rate_by_band": by_band}


# ----------------------------------------------------------------------------- stage 1

def _write_zip(out_dir: Path, zip_name: str, names) -> Path:
    z = out_dir / zip_name
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for n in names:
            f.write(out_dir / n, n)
    return z


def run_b2_analysis(drive_root, out_dir, min_train: int = MIN_TRAIN_PER_CLASS, min_val: int = MIN_VAL_PER_CLASS) -> dict:
    """Stage 1. Needs B1 output (candidates.csv, members.csv) in out_dir. Test labels are never used."""
    out_dir, exports = Path(out_dir), export_root(drive_root)
    cand = pd.read_csv(out_dir / "candidates.csv")
    mem = pd.read_csv(out_dir / "members.csv")
    cand = cand[cand.n_tx >= 3].reset_index(drop=True)            # groups used for learning (members exist for these)

    gaddr = group_addresses(exports, mem)                          # structure only, no labels
    overlap = address_overlap(gaddr, cand)
    pairs = near_duplicate_pairs(gaddr, cand)
    dups = duplicate_group_ids(pairs, cand)
    addr_n = address_counts(gaddr, cand)

    labels = load_labels(exports)
    labels = labels[labels.step <= 41]                             # test labels are dropped immediately
    counts = group_label_counts(mem, labels, cand, ("train", "val"))
    assert not (counts.split == "test").any()
    counts_d = counts[~counts.network_id.isin(dups)]               # distinct examples only
    table = rule_table(counts_d)
    summary = rule_summary(table)
    selected = select_rule(summary, min_train, min_val)
    verdict = go_no_go(summary, selected, min_train, min_val)
    chk_rule = rule_by_name(selected or LENIENT_RULE)
    conf = confound_check(counts_d, chk_rule, addr_n)

    outputs = {"address_overlap.csv": overlap, "near_duplicate_pairs.csv": pairs,
               "group_address_counts.csv": addr_n, "group_label_counts_trainval.csv": counts,
               "rule_table.csv": table, "rule_summary.csv": summary.reset_index(),
               "confound_auc.csv": conf["auc"], "positive_rate_by_band.csv": conf["positive_rate_by_band"],
               "duplicate_group_ids.csv": pd.DataFrame({"network_id": dups})}
    for name, df in outputs.items():
        df.to_csv(out_dir / name, index=False)
    sel = {**verdict, "confound_check_rule": chk_rule.name, "n_duplicates_dropped": len(dups),
           "n_groups_trainval": len(counts), "test_labels_read": False}
    (out_dir / "b2_selection.json").write_text(json.dumps(sel, indent=2))
    small = [n for n in outputs if n not in ("group_label_counts_trainval.csv", "group_address_counts.csv")]
    zpath = _write_zip(out_dir, "phase08_B2_analysis.zip", small + ["b2_selection.json"])
    return {"selection": sel, "overlap": overlap, "pairs": pairs, "summary": summary, "table": table,
            "confound": conf, "zip": zpath}


# ----------------------------------------------------------------------------- stage 2

def run_b2_lock_and_test(drive_root, out_dir) -> dict:
    """Stage 2. Lock the rule selected in stage 1, THEN count test once. Refuses a second test count."""
    out_dir, exports = Path(out_dir), export_root(drive_root)
    sel_path, lock_path, test_path = out_dir / "b2_selection.json", out_dir / "proxy_rule_locked.json", out_dir / "proxy_targets_test.csv"
    sel = json.loads(sel_path.read_text())
    if sel["selected_rule"] is None:
        raise RuntimeError(f"No rule met the GO criterion (decision: {sel['decision']}); nothing to lock. "
                           "Decide the scope with the team before touching test labels.")
    if test_path.exists():
        raise FileExistsError("Test split was already counted; the rule is locked and the count is final.")
    rule = rule_by_name(sel["selected_rule"])
    if lock_path.exists():                                         # resume after an interrupted run
        assert json.loads(lock_path.read_text())["rule_name"] == rule.name, "lock file differs from selection"
    else:
        lock_path.write_text(json.dumps({
            "rule_name": rule.name, "rule": asdict(rule), "locked_utc": datetime.now(timezone.utc).isoformat(),
            "selection_file_sha256": sha256(sel_path),
            "trainval_counts_sha256": sha256(out_dir / "group_label_counts_trainval.csv"),
            "criterion": "strictest rule with >= min_train/min_val positives and negatives (train/val only)",
            "test_labels_read_before_lock": False}, indent=2))
    # ---- only now are test labels read
    cand = pd.read_csv(out_dir / "candidates.csv")
    cand = cand[cand.n_tx >= 3].reset_index(drop=True)
    mem = pd.read_csv(out_dir / "members.csv")
    dups = set(pd.read_csv(out_dir / "duplicate_group_ids.csv").network_id)
    labels = load_labels(exports)
    tv = pd.read_csv(out_dir / "group_label_counts_trainval.csv")
    te = group_label_counts(mem, labels, cand, ("test",))
    for name, df in (("train", tv[tv.split == "train"]), ("val", tv[tv.split == "val"]), ("test", te)):
        df = df[~df.network_id.isin(dups)]
        apply_rule(df, rule).to_csv(out_dir / f"proxy_targets_{name}.csv", index=False)
    t = apply_rule(te[~te.network_id.isin(dups)], rule)
    t["period"] = np.where(t.step == 42, "42", "43-49")
    t["size_band"] = t.n_tx.map(band_of)
    summ = pd.concat([t.groupby(["period", "size_band"]).status.value_counts().unstack(fill_value=0).reset_index(),
                      t.groupby("period").status.value_counts().unstack(fill_value=0).reset_index().assign(size_band="all")],
                     ignore_index=True)
    for s in STATUSES:
        if s not in summ:
            summ[s] = 0
    summ[list(STATUSES)] = summ[list(STATUSES)].fillna(0).astype(int)
    summ = summ[["period", "size_band", *STATUSES]]
    summ.to_csv(out_dir / "test_count_summary.csv", index=False)
    zpath = _write_zip(out_dir, "phase08_B2_final.zip", ["proxy_rule_locked.json", "b2_selection.json", "test_count_summary.csv"])
    return {"rule": rule, "test_summary": summ, "zip": zpath}
