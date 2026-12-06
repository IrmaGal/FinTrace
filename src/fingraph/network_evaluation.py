"""Experiment 7: budget metrics. This is the ONLY place where labels are used (after selection is frozen).

Unknown (y = -1) is never treated as a false positive or as licit; it is reported on its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def evaluate_selection(sel: pd.DataFrame, labels: pd.DataFrame, period_steps, **tags) -> dict:
    """Metrics for one selection (columns tx_global, step, target_step) within one period.

    Unique transactions only: a transaction reached twice is counted once.
    """
    steps = list(period_steps)
    lab = labels.set_index("tx_global")["y"]
    sub = sel[sel["target_step"].isin(steps)].drop_duplicates("tx_global")
    y = lab.reindex(sub["tx_global"]).to_numpy()
    assert not np.isnan(y.astype(float)).any(), "selected transaction without a label row"
    ill, lic, unk = int((y == 1).sum()), int((y == 0).sum()), int((y == -1).sum())
    pool = labels[labels["step"].isin(steps)]
    p_ill, p_lic = int((pool.y == 1).sum()), int((pool.y == 0).sum())
    n = len(sub)
    return {**tags,
            "period": f"{min(steps)}-{max(steps)}" if len(steps) > 1 else str(steps[0]),
            "reviewed": n, "illicit": ill, "licit": lic, "unknown": unk,
            "period_tx": len(pool), "period_illicit": p_ill, "period_licit": p_lic,
            "recall_known_illicit": ill / p_ill if p_ill else np.nan,
            "precision_labeled": ill / (ill + lic) if ill + lic else np.nan,  # NA when nothing labeled
            "illicit_share_reviewed": ill / n if n else np.nan,  # lower bound only (unknown not counted)
            "base_rate_labeled": p_ill / (p_ill + p_lic) if p_ill + p_lic else np.nan,
            "earlier_context_share": float((sub["step"] < sub["target_step"]).mean()) if n else np.nan}


def evaluate_all(selections: pd.DataFrame, labels: pd.DataFrame, periods: dict) -> pd.DataFrame:
    """`selections` has columns method, model, budget plus the selection columns."""
    rows = []
    for (method, model, budget), sel in selections.groupby(["method", "model", "budget"], sort=True):
        for name, steps in periods.items():
            rows.append(evaluate_selection(sel, labels, steps, method=method, model=model,
                                           budget=budget, period_name=name))
    return pd.DataFrame(rows)
