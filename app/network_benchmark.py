"""Repeated evaluation of the existing synthetic network experiment."""
from statistics import mean, pstdev
from network_lab import run_network_lab

METHODS = ("score", "leiden", "fintrace")
SEEDS = range(1000, 1100)

def run_network_benchmark(budget, signal):
    if type(budget) is not int or budget not in (6, 12, 18):
        raise ValueError("Neispravan budzet.")
    if type(signal) is not int or signal not in (2, 4, 6):
        raise ValueError("Neispravan nivo signala.")

    results = {
        name: {
            "nodes": [],
            "edges": [],
            "wins": 0,
            "ties": 0
        }
        for name in METHODS
    }

    for seed in SEEDS:
        example = run_network_lab(
            seed=seed,
            budget=budget,
            signal=signal
        )
        methods = example["methods"]
        best = max(
            methods[name]["edge_recall"]
            for name in METHODS
        )
        leaders = [
            name for name in METHODS
            if methods[name]["edge_recall"] == best
        ]

        for name in METHODS:
            row = methods[name]
            stats = results[name]
            stats["nodes"].append(row["recall"])
            stats["edges"].append(row["edge_recall"])

            if name in leaders:
                if len(leaders) == 1:
                    stats["wins"] += 1
                else:
                    stats["ties"] += 1

    return {
        "count": len(SEEDS),
        "budget": budget,
        "signal": signal,
        "methods": [
            {
                "id": name,
                "node_mean": mean(results[name]["nodes"]),
                "edge_mean": mean(results[name]["edges"]),
                "edge_std": pstdev(results[name]["edges"]),
                "wins": results[name]["wins"],
                "ties": results[name]["ties"]
            }
            for name in METHODS
        ]
    }