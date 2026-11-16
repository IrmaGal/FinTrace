"""Validation metrics and chronological inference for Phase 06."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from .metrics import choose_f1_threshold, evaluate
from .hetero_models import MemoryBank


@torch.no_grad()
def predict(model, prepared, start, end, device, hidden_dim):
    """Replay history using fixed weights; return scores for all target TXs."""
    if not 1 <= start <= end <= max(prepared.snapshots):
        raise ValueError("Invalid prediction period")
    model.eval()
    temporal = getattr(model, "temporal", False)
    bank = MemoryBank(len(prepared.addresses), hidden_dim) if temporal else None
    rows = []
    for step in range(1 if temporal else start, end + 1):
        s = prepared.snapshots[step].to(device)
        r = model(s, bank.read(s) if bank else None)
        if not torch.isfinite(r.logits).all():
            raise FloatingPointError(f"Non-finite predictions at step {step}")
        if bank is not None:
            if not torch.isfinite(r.addr_z).all():
                raise FloatingPointError(f"Non-finite memory at step {step}")
            bank.commit(s, r)
        if step >= start:
            ids = s.tx_global.cpu().numpy()
            rows.append(pd.DataFrame({
                "txId": prepared.tx_ids[ids], "step": step,
                "y": s.y.cpu().numpy(),
                "score": torch.sigmoid(r.logits).cpu().numpy(),
                "logit": r.logits.cpu().numpy(),
            }))
    return pd.concat(rows, ignore_index=True)


def known(pred):
    return pred.loc[pred.y.isin([0, 1])].copy()


def validation_ap(pred):
    k = known(pred)
    if k.y.nunique() != 2:
        raise ValueError("Validation must contain both known classes")
    return float(average_precision_score(k.y, k.score))


def summarize(pred, threshold=None):
    """Threshold selected on validation only; all metrics use known labels."""
    k = known(pred)
    if k.y.nunique() != 2:
        raise ValueError("Both classes required for pooled metrics")
    if threshold is None:
        threshold = choose_f1_threshold(k.y.to_numpy(), k.score.to_numpy())
    return evaluate(k.y.to_numpy(), k.score.to_numpy(), float(threshold))


def by_step(pred, threshold):
    rows = []
    for step, g in pred.groupby("step", sort=True):
        k = known(g)
        row = {"step": int(step), "all_transactions": len(g),
               "unknown": int((g.y == -1).sum()), "n": len(k),
               "positives": int((k.y == 1).sum()), "threshold": float(threshold)}
        if k.y.nunique() == 2:
            row.update(summarize(k, threshold))
        else:
            # No meaningful two-class ranking metric for this step.
            row.update({m: np.nan for m in ("pr_auc", "roc_auc", "precision",
                        "recall", "f1", "precision_at_100_or_less",
                        "recall_at_100_or_less")})
        rows.append(row)
    return pd.DataFrame(rows)


def validation_loss(pred, pos_weight):
    """Weighted logistic loss, normalized like training, using training weights."""
    k = known(pred)
    y = k.y.to_numpy(dtype=float)
    z = k.logit.to_numpy(dtype=float)
    w = np.where(y == 1, pos_weight, 1.)
    return float(np.sum(w * np.logaddexp(0., (1. - 2. * y) * z)) / w.sum())
