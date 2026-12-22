"""Retrospective evaluation of the exported Experiment 6 predictions."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

MODELS = {
    "GraphSAGE": "GraphSAGE",
    "HeteroGraphSAGE": "HeteroGraphSAGE",
    "RATH-Temporal": "RATH-FinTrace"
}

PERIODS = {
    "all": (42, 49),
    "early": (42, 42),
    "late": (43, 49)
}

KEYS = ["tx_global", "step"]

def find_exports(data):
    data = Path(data)
    project = Path(__file__).resolve().parents[1]

    candidates = [
        data,
        data / "exp07_exports",
        project / "outputs" / "phase06" / "final_C6_C9" / "exp07_exports"
    ]

    if data.is_dir():
        candidates.extend(
            p.parent.parent
            for p in data.rglob("labels_evaluation_only.csv")
        )

    for root in candidates:
        if (
            root / "graph" / "labels_evaluation_only.csv"
        ).is_file() and all(
            (root / model / "all_scores.csv").is_file()
            for model in MODELS
        ):
            return root

    raise ValueError(
        "Nedostaju all_scores.csv ili labels_evaluation_only.csv u izvozu modela."
    )

def counts(y, flagged):
    tp = int(((y == 1) & flagged).sum())
    fp = int(((y == 0) & flagged).sum())
    fn = int(((y == 1) & ~flagged).sum())
    tn = int(((y == 0) & ~flagged).sum())

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "flagged": int(flagged.sum()),
        "unknown_flagged": int(((y == -1) & flagged).sum()),
        "recall": tp / (tp + fn) if tp + fn else None,
        "precision": tp / (tp + fp) if tp + fp else None
    }

@lru_cache(maxsize=1)
def evaluate_models(data):
    root = find_exports(data)

    labels = pd.read_csv(
        root / "graph" / "labels_evaluation_only.csv",
        usecols=KEYS + ["y"]
    )

    labels = labels[labels.step.between(42, 49)]

    if labels.empty or not labels.y.isin([-1, 0, 1]).all():
        raise ValueError("Neispravne testne oznake.")

    if labels.duplicated(KEYS).any():
        raise ValueError("Testne oznake sadrze duplikate.")

    manifest = root / "manifest.json"

    meta = (
        json.loads(manifest.read_text(encoding="utf-8"))
        if manifest.is_file() else {}
    )

    thresholds = {
        item["name"]: float(item["threshold"])
        for item in meta.get("exports", [])
        if item.get("seed") == 42 and "threshold" in item
    }

    result = []

    for model, name in MODELS.items():
        columns = KEYS + ["score", "logit", "predicted"]

        scores = pd.read_csv(
            root / model / "all_scores.csv",
            usecols=lambda c: c in columns
        )

        scores = scores[scores.step.between(42, 49)]

        frame = labels.merge(
            scores,
            on=KEYS,
            how="outer",
            validate="one_to_one",
            indicator=True
        )

        if not frame["_merge"].eq("both").all():
            raise ValueError(
                f"{name}: skorovi i oznake nisu poravnati."
            )

        if (
            not np.isfinite(
                frame[["score", "logit"]].to_numpy()
            ).all()
            or not frame.score.between(0, 1).all()
        ):
            raise ValueError(f"{name}: neispravni skorovi.")

        threshold = thresholds.get(model)

        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError(f"{name}: neispravan originalni prag.")

        if (
            "predicted" in frame
            and not frame.predicted.isin([0, 1]).all()
        ):
            raise ValueError(f"{name}: neispravne predikcije.")

        periods = {}

        for key, (start, end) in PERIODS.items():
            subset = frame[frame.step.between(start, end)]

            y = subset.y.to_numpy()
            score = subset.score.to_numpy()
            known = subset[subset.y.isin([0, 1])]

            ap = (
                float(average_precision_score(known.y, known.score))
                if known.y.nunique() == 2
                else None
            )

            original = None

            if "predicted" in subset:
                original = counts(
                    y,
                    subset.predicted.to_numpy() == 1
                )
            elif threshold is not None:
                original = counts(y, score >= threshold)

            periods[key] = {
                "ap": ap,
                "total": len(subset),
                "unknown": int((y == -1).sum()),
                "original": original,
                "manual": [
                    counts(y, score >= i / 100)
                    for i in range(101)
                ]
            }

        result.append({
            "name": name,
            "threshold": threshold,
            "periods": periods
        })

    return {"models": result}