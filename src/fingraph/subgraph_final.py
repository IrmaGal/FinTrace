"""Experiment 8, phase E orchestration: lock -> fit on steps 1-41 -> freeze test scores -> read test labels -> evaluate.

Order is part of the protocol and is enforced here:
  1. the lock file is written BEFORE any test label is read,
  2. the group scores for the test steps are written to disk BEFORE any test label is read,
  3. only then labels (budget counting) and `proxy_targets_test.csv` (descriptive view) are loaded.
A finished evaluation cannot be repeated (FileExistsError); an interrupted run resumes from the frozen scores.
"""

from __future__ import annotations

import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .network_data import load_labels, sha256
from .network_discovery import load_scores, score_only_global, score_only_per_step, step_budgets
from .subgraph_data import environment_info, export_root
from .subgraph_evaluation import (BUDGETS, GROUP_MODELS, PERIODS, budget_rows, count_review, extra_unique_illicit,
                                  group_order, ordered_members, proxy_test_view, random_groups_counts,
                                  review_from_groups)
from .subgraph_features import ALL_FEATURES
from .subgraph_models import (MODEL_FEATURES, NN_PARAMS, SEEDS, XGB_PARAMS, fit_predict_mlp, fit_predict_sage,
                              fit_predict_size, fit_predict_xgb)
from .subgraph_training import build_graph_store, load_labeled, top3_logit_mean

FINAL_MODELS = ("size_control", "S1", "S2", "S3")           # S0 needs no training
# Exp7 README (RATH seed 42): known illicit found by score-only, used only as a regression check of this pipeline.
EXP7_REFERENCE = {("score_only_global", "42-49"): (49, 153, 187), ("score_only_per_step", "42-49"): (8, 54, 106),
                  ("score_only_global", "42"): (57, 188, 197), ("score_only_global", "43-49"): (0, 0, 0)}


def load_test_groups(drive_root, out_dir) -> pd.DataFrame:
    """Features of the test groups (steps 42-49) plus S0. No labels are involved."""
    out_dir = Path(out_dir)
    gf = pd.read_csv(out_dir / "group_features.csv")
    T = gf[gf.split == "test"].copy()
    assert len(T) and T.step.min() >= 42
    mem = pd.read_csv(out_dir / "members.csv")
    mem = mem[mem.network_id.isin(set(T.network_id))]
    T = T.merge(top3_logit_mean(mem, load_scores(export_root(drive_root), "RATH-Temporal")), on="network_id")
    return T.sort_values(["step", "network_id"]).reset_index(drop=True)


def write_lock(path: Path, out_dir: Path, D: pd.DataFrame, T: pd.DataFrame, seeds, n_random: int) -> dict:
    lock = {
        "schema_version": 1, "locked_utc": datetime.now(timezone.utc).isoformat(),
        "test_labels_read_before_lock": False, "models": list(GROUP_MODELS), "trained_models": list(FINAL_MODELS),
        "seeds": list(seeds), "score_ensemble": "mean probability over seeds",
        "training_groups": {"steps": "1-41", "n_groups": len(D), "n_pos": int(D.y.sum()), "n_neg": int((1 - D.y).sum())},
        "test_pool": {"steps": "42-49", "n_groups": len(T), "min_tx_per_group": 3},
        "features": MODEL_FEATURES, "all_computed_features": ALL_FEATURES, "xgboost": XGB_PARAMS, "nn": NN_PARAMS,
        "periods": {k: list(v) for k, v in PERIODS.items()}, "budgets": list(BUDGETS),
        "group_ranking": "descending model score, ties by network_id", "within_group_order": "RATH logit descending, ties by tx_global",
        "truncation": "last group cut at the budget; unique TX", "random_group_repetitions": n_random,
        "s0": "mean of the 3 highest RATH-Temporal logits (seed 42 export) in the group",
        "hashes": {n: sha256(out_dir / n) for n in ("group_features.csv", "candidates.csv", "members.csv", "c2_config.json",
                                                     "proxy_rule_locked.json", "node_features.csv", "group_tt_edges.csv")},
        "environment": environment_info()}
    path.write_text(json.dumps(lock, indent=2, default=str))
    return lock


def fit_and_score(D: pd.DataFrame, T: pd.DataFrame, store: dict, seeds, log=print) -> pd.DataFrame:
    """Fit every trainable model on ALL labeled groups of steps 1-41; score the test groups."""
    out = T[["network_id", "step", "n_tx", "s0"]].rename(columns={"s0": "S0"}).copy()
    out["size_control"] = fit_predict_size(D, T, 42)[0]
    for name, fn in (("S1", lambda s: fit_predict_xgb(D, T, s)[0]), ("S2", lambda s: fit_predict_mlp(D, T, s)[0]),
                     ("S3", lambda s: fit_predict_sage(D, T, s, store)[0])):
        out[name] = np.mean([fn(s) for s in seeds], axis=0)
        if log:
            log(f"{name}: fitted on {len(D)} groups, {len(seeds)} seeds")
    return out


def run_phase_e(drive_root, out_dir, seeds=SEEDS, n_random: int = 200, log=print) -> dict:
    out_dir = Path(out_dir)
    e_dir = out_dir / "E_final"
    e_dir.mkdir(parents=True, exist_ok=True)
    exports = export_root(drive_root)
    if (e_dir / "budget_metrics.csv").exists():
        raise FileExistsError("The final evaluation was already run; results are final and not repeated.")

    # ---- 1. inputs without test labels, then the lock
    D = load_labeled(drive_root, out_dir)
    T = load_test_groups(drive_root, out_dir)
    lock_path, scores_path = e_dir / "locked_protocol.json", e_dir / "test_group_scores.csv"
    if lock_path.exists():
        lock = json.loads(lock_path.read_text())
        assert lock["training_groups"]["n_groups"] == len(D) and lock["seeds"] == list(seeds), "lock does not match this run"
    else:
        lock = write_lock(lock_path, out_dir, D, T, seeds, n_random)

    # ---- 2. fit on steps 1-41 and freeze the test scores (still no test label read)
    if scores_path.exists():
        scores_g = pd.read_csv(scores_path)
    else:
        nodes, edges = pd.read_csv(out_dir / "node_features.csv"), pd.read_csv(out_dir / "group_tt_edges.csv")
        store = build_graph_store(nodes, edges, set(D.network_id) | set(T.network_id))
        scores_g = fit_and_score(D, T, store, seeds, log)
        scores_g.to_csv(scores_path, index=False)

    # ---- 3. only now labels
    labels = load_labels(exports)
    y_by_tx = labels.set_index("tx_global")["y"]
    tx_scores = load_scores(exports, "RATH-Temporal")
    members = pd.read_csv(out_dir / "members.csv")
    members = members[members.network_id.isin(set(scores_g.network_id))]
    ordered = ordered_members(members, tx_scores)

    rows, reviews, illicit_sets, checks = [], [], {}, []

    def add_check(name, ok, detail="", hard=True):
        checks.append({"check": name, "passed": bool(ok), "severity": "hard" if hard else "soft", "detail": str(detail)})

    pool_tx = set(members.tx_global)
    for period, (a, b) in PERIODS.items():
        steps = list(range(a, b + 1))
        lab_p = labels[labels.step.between(a, b)]
        totals = {"illicit": int((lab_p.y == 1).sum()), "n_tx": len(lab_p)}
        in_pool = lab_p.tx_global.isin(pool_tx)
        add_check(f"{period}: candidate pool covers every TX", in_pool.all(), f"{int(in_pool.sum())}/{len(lab_p)}")
        add_check(f"{period}: candidate ceiling (known illicit in pool / all)",
                  (lab_p[in_pool].y == 1).sum() == totals["illicit"], f"{int((lab_p[in_pool].y == 1).sum())}/{totals['illicit']}")
        groups_p = scores_g[scores_g.step.between(a, b)].network_id.tolist()
        for B in BUDGETS:
            sels = {"score_only_global": score_only_global(tx_scores, steps, B),
                    "score_only_per_step": score_only_per_step(tx_scores, steps, step_budgets(tx_scores, steps, B))}
            for m in GROUP_MODELS:
                r = review_from_groups(group_order(scores_g, m, (a, b)), ordered, B)
                sels[f"groups_{m}"] = r
                reviews.append(r.assign(method=f"groups_{m}", period=period, budget=B))
            for name, sel in sels.items():
                rows.append(budget_rows(name, period, B, count_review(sel.tx_global, y_by_tx), totals,
                                        sel.network_id.nunique() if "network_id" in sel else np.nan))
                illicit_sets[(name, period, B)] = sel.tx_global
            cnt, ng = random_groups_counts(groups_p, ordered, y_by_tx, B, n_random, seed=7)
            rows.append(budget_rows("random_groups", period, B, cnt, totals, ng))
            rows.append(budget_rows("random_tx_expected", period, B,
                                    {"actual_budget": B, "n_illicit": B * totals["illicit"] / totals["n_tx"], "n_licit": np.nan,
                                     "n_unknown": np.nan}, totals))
    budget = pd.DataFrame(rows)
    for (m, p), ref in EXP7_REFERENCE.items():
        got = tuple(int(budget[(budget.method == m) & (budget.period == p) & (budget.budget == B)].n_illicit.iloc[0]) for B in BUDGETS)
        add_check(f"Exp7 regression: {m} {p} = {ref}", got == ref, got, hard=False)

    extra = []
    for period in PERIODS:
        for B in BUDGETS:
            base = illicit_sets[("score_only_per_step", period, B)]
            for name in [f"groups_{m}" for m in GROUP_MODELS] + ["score_only_global"]:
                extra.append({"period": period, "budget": B, "method": name, "baseline": "score_only_per_step",
                              **extra_unique_illicit(illicit_sets[(name, period, B)], base, y_by_tx)})
    extra = pd.DataFrame(extra).rename(columns={"only_a": "only_method", "only_b": "only_baseline"})

    # ---- 4. descriptive proxy view (test proxy targets are read only now)
    targets = pd.read_csv(out_dir / "proxy_targets_test.csv")
    proxy_metrics, proxy_ranks = proxy_test_view(scores_g, targets)
    add_check("test proxy groups are exactly the scored test groups", set(targets.network_id) <= set(scores_g.network_id))

    review_all = pd.concat(reviews, ignore_index=True)
    checks_df = pd.DataFrame(checks)
    summary = {"hard_checks_passed": bool(checks_df[checks_df.severity == "hard"].passed.all()),
               "test_labels_read_after_lock": True, "n_test_groups": len(scores_g),
               "n_test_positive_groups": int((targets.proxy_y == 1).sum())}
    outputs = {"budget_metrics.csv": budget, "extra_unique_illicit.csv": extra, "test_proxy_metrics.csv": proxy_metrics,
               "test_proxy_ranks.csv": proxy_ranks, "checks_E.csv": checks_df, "ranked_review_transactions.csv": review_all}
    for name, df in outputs.items():
        df.to_csv(e_dir / name, index=False)
    (e_dir / "final_summary.json").write_text(json.dumps(summary, indent=2))
    z = e_dir / "phase08_E_final_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for n in ("locked_protocol.json", "test_group_scores.csv", "budget_metrics.csv", "extra_unique_illicit.csv",
                  "test_proxy_metrics.csv", "test_proxy_ranks.csv", "checks_E.csv", "final_summary.json"):
            f.write(e_dir / n, n)
    return {"budget": budget, "extra": extra, "proxy_metrics": proxy_metrics, "proxy_ranks": proxy_ranks,
            "checks": checks_df, "summary": summary, "scores": scores_g, "lock": lock, "zip": z}
