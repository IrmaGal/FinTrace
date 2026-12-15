"""Experiment 8, phase E: budget evaluation and descriptive proxy view on the test steps (42-49).

Everything here is pure functions over tables, so it can be tested without the real data. Rules fixed in advance:
  * candidate pool of a period = all Leiden groups (>= 3 TX) of its steps; groups are TX-disjoint
  * groups are ranked by a model score (descending, ties by network_id); inside a group the TX are ordered by
    RATH logit (descending, ties by tx_global) - the same rule for every method
  * a review takes whole groups in order and truncates the last one at the budget B (unique TX, like Exp7)
  * unknown is neither a hit nor a false positive; labels are only used to COUNT, never to rank
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS = {"42-49": (42, 49), "42": (42, 42), "43-49": (43, 49)}
BUDGETS = (100, 500, 1000)
GROUP_MODELS = ("size_control", "S0", "S1", "S2", "S3")


def ordered_members(members: pd.DataFrame, scores: pd.DataFrame) -> dict:
    """network_id -> TX ids ordered by logit (highest first), ties by tx_global."""
    m = members.merge(scores[["tx_global", "logit"]], on="tx_global", how="left", validate="many_to_one")
    assert m.logit.notna().all(), "member TX without a score"
    m = m.sort_values(["network_id", "logit", "tx_global"], ascending=[True, False, True], kind="mergesort")
    return {g: d.tx_global.to_numpy() for g, d in m.groupby("network_id", sort=False)}


def group_order(scores: pd.DataFrame, model: str, steps) -> list:
    d = scores[scores.step.between(steps[0], steps[1])]
    return d.sort_values([model, "network_id"], ascending=[False, True], kind="mergesort").network_id.tolist()


def review_from_groups(order: list, ordered: dict, budget: int) -> pd.DataFrame:
    """Whole groups in `order`; the last group is cut at the budget."""
    tx, gid = [], []
    for g in order:
        take = ordered[g][: budget - len(tx)]
        tx.extend(take.tolist())
        gid.extend([g] * len(take))
        if len(tx) >= budget:
            break
    return pd.DataFrame({"rank": np.arange(1, len(tx) + 1), "tx_global": tx, "network_id": gid})


def count_review(tx_ids, y_by_tx: pd.Series) -> dict:
    y = y_by_tx.reindex(list(tx_ids))
    assert y.notna().all(), "reviewed TX without a label row"
    return {"actual_budget": len(y), "n_illicit": int((y == 1).sum()), "n_licit": int((y == 0).sum()),
            "n_unknown": int((y == -1).sum())}


def budget_rows(method: str, period: str, budget: int, counts: dict, totals: dict, n_groups=np.nan) -> dict:
    known = counts["n_illicit"] + counts["n_licit"]
    return {"method": method, "period": period, "budget": budget, **counts,
            "recall_known": counts["n_illicit"] / totals["illicit"] if totals["illicit"] else np.nan,
            "precision_known": counts["n_illicit"] / known if known else np.nan,
            "known_illicit_fraction_all": counts["n_illicit"] / counts["actual_budget"] if counts["actual_budget"] else np.nan,
            "n_groups_touched": n_groups}


def random_groups_counts(groups: list, ordered: dict, y_by_tx: pd.Series, budget: int, reps: int, seed: int) -> dict:
    """Average counts when groups are visited in random order (chance level on the same candidate pool)."""
    rng = np.random.RandomState(seed)
    acc = []
    for _ in range(reps):
        order = [groups[i] for i in rng.permutation(len(groups))]
        r = review_from_groups(order, ordered, budget)
        acc.append({**count_review(r.tx_global, y_by_tx), "n_groups": r.network_id.nunique()})
    d = pd.DataFrame(acc).mean()
    return {"actual_budget": float(d.actual_budget), "n_illicit": float(d.n_illicit), "n_licit": float(d.n_licit),
            "n_unknown": float(d.n_unknown)}, float(d.n_groups)


def extra_unique_illicit(sel_a: pd.Series, sel_b: pd.Series, y_by_tx: pd.Series) -> dict:
    """Known illicit TX found only by A / only by B / by both (unique TX, unknown ignored)."""
    a = {t for t in sel_a if y_by_tx.get(t) == 1}
    b = {t for t in sel_b if y_by_tx.get(t) == 1}
    return {"only_a": len(a - b), "only_b": len(b - a), "both": len(a & b)}


# ----------------------------------------------------------------------------- proxy view on test groups

def proxy_test_view(scores: pd.DataFrame, targets: pd.DataFrame, models=GROUP_MODELS):
    """Descriptive only (3 positive groups per late period cannot support a comparison).
    Returns (metrics per model and period, rank of every positive group per model)."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    t = scores.merge(targets[["network_id", "status", "proxy_y"]], on="network_id", how="left")
    mrows, rrows = [], []
    for period, (a, b) in PERIODS.items():
        d = t[t.step.between(a, b)]
        lab = d[d.proxy_y.notna()]
        for m in models:
            pos, neg = int((lab.proxy_y == 1).sum()), int((lab.proxy_y == 0).sum())
            mrows.append({"period": period, "model": m, "n_groups": len(d), "n_pos": pos, "n_neg": neg,
                          "AP": float(average_precision_score(lab.proxy_y, lab[m])) if pos and neg else np.nan,
                          "AUC": float(roc_auc_score(lab.proxy_y, lab[m])) if pos and neg else np.nan,
                          "note": "too few positive groups for any comparison" if pos < 10 else ""})
            rank = d[m].rank(ascending=False, method="min")
            for _, r in d[d.proxy_y == 1].iterrows():
                rrows.append({"period": period, "model": m, "network_id": r.network_id, "n_tx": r.n_tx,
                              "rank_among_all_groups": int(rank.loc[r.name]), "n_groups": len(d)})
    return pd.DataFrame(mrows), pd.DataFrame(rrows)
