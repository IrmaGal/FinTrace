from pathlib import Path

import pandas as pd

from fingraph.network_data import load_labels
from fingraph.network_discovery import (
    load_scores,
    step_budgets,
    score_only_global,
    score_only_per_step,
    leiden_partition_step,
    select_leiden,
)
from fingraph.network_fintrace import (
    FinTraceConfig,
    step_context,
    select_fintrace,
)
from fingraph.network_evaluation import evaluate_selection
from fingraph.subgraph_evaluation import (
    ordered_members,
    group_order,
    review_from_groups,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "app_data"

MODELS = {
    "RATH-FinTrace": "RATH-Temporal",
    "GraphSAGE": "GraphSAGE",
    "HeteroGraphSAGE": "HeteroGraphSAGE",
}

PERIODS = {
    "Kompletan test (42–49)": list(range(42, 50)),
    "Rani period (42)": [42],
    "Kasni period (43–49)": list(range(43, 50)),
}

CONFIG = FinTraceConfig(
    seed_fraction=0.2,
    max_size=10,
    w_risk=0.3,
    w_sim=0.5,
    w_link=0.2,
)


def run_investigation(model, period, budget):
    steps = PERIODS[period]
    model_id = MODELS[model]

    scores = load_scores(DATA, model_id)
    allocation = step_budgets(scores, steps, budget)

    selections = {}

    # Metoda 1: globalno rangiranje
    selections["Score-only global"] = score_only_global(
        scores, steps, budget
    )

    # Metoda 2: rangiranje po vremenskim koracima
    selections["Score-only temporal"] = score_only_per_step(
        scores, steps, allocation
    )

    # Metoda 3: Leiden detekcija zajednica
    partitions = {
        step: leiden_partition_step(
            DATA,
            step,
            hub_cap=30,
            resolution=1.0,
            seed=42,
        )
        for step in steps
    }

    selections["Leiden"] = select_leiden(
        partitions,
        scores,
        allocation,
        top_m=5,
    )

    # Metoda 4: FinTrace risk-aware expansion
    contexts = {
        step: step_context(
            DATA, model_id, step, hub_cap=30
        )
        for step in steps
    }

    selections["FinTrace F3"] = select_fintrace(
        contexts, allocation, CONFIG
    )

    # Metode iz Eksperimenta 8, ako postoje rezultati
    group_file = DATA / "phase08/test_group_scores.csv"
    member_file = DATA / "phase08/members.csv"

    if (
        model_id == "RATH-Temporal"
        and group_file.exists()
        and member_file.exists()
    ):
        groups = pd.read_csv(group_file)
        members = pd.read_csv(member_file)

        members = members[
            members["network_id"].isin(groups["network_id"])
        ]

        ordered = ordered_members(members, scores)

        for group_model in ["S0", "S1", "S2", "S3"]:
            order = group_order(
                groups,
                group_model,
                (min(steps), max(steps)),
            )

            result = review_from_groups(
                order, ordered, budget
            )

            result = result.merge(
                scores[["tx_global", "step"]],
                on="tx_global",
                validate="one_to_one",
            )

            result["target_step"] = result["step"]

            selections[f"Groups {group_model}"] = result

    # Tek nakon formiranja selekcija učitavamo oznake
    labels = load_labels(DATA)

    summary = []

    for method, selected in selections.items():
        metrics = evaluate_selection(
            selected,
            labels,
            steps,
            method=method,
        )

        summary.append(metrics)

    return selections, pd.DataFrame(summary)


def transaction_details(selection, model):
    model_id = MODELS[model]

    scores = pd.read_csv(
        DATA / model_id / "all_scores.csv",
        dtype={"txId": str},
    )

    labels = load_labels(DATA)

    result = selection.merge(
        scores[["tx_global", "txId", "score", "logit"]],
        on="tx_global",
        validate="one_to_one",
    )

    result = result.merge(
        labels[["tx_global", "y"]],
        on="tx_global",
        validate="one_to_one",
    )

    result["status"] = result["y"].map({
        1: "Illicit",
        0: "Licit",
        -1: "Unknown",
    })

    return result