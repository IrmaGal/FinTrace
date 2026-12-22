"""Check the local files and imports required by the FinTrace application."""
from importlib import import_module
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "app_data"
LAB = ROOT / "outputs" / "lab_models"

MODELS = (
    "GraphSAGE",
    "HeteroGraphSAGE",
    "RATH-Temporal"
)

STEPS = range(42, 50)

MODULES = (
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "igraph",
    "networkx",
    "plotly",
    "xgboost",
    "torch",
    "fingraph"
)

def missing_historical_files(include_groups=False):
    files = [
        DATA / "graph" / "labels_evaluation_only.csv"
    ]

    files.extend(
        DATA / "graph" / f"step_{s:02d}.npz"
        for s in STEPS
    )

    for model in MODELS:
        files.append(
            DATA / model / "all_scores.csv"
        )

        files.extend(
            DATA / model / f"step_{s:02d}.npz"
            for s in STEPS
        )

    if include_groups:
        files.extend([
            DATA / "phase08" / "members.csv",
            DATA / "phase08" / "test_group_scores.csv"
        ])

    return missing(files)

def missing_lab_files():
    return missing([
        LAB / "manifest.json",
        LAB / "s1_directed.json",
        LAB / "s1_undirected.json",
        LAB / "s3_graphsage.pt"
    ])

def missing(files):
    return [
        path for path in files
        if not path.is_file() or path.stat().st_size == 0
    ]

def main():
    absent = (
        missing_historical_files(include_groups=True)
        + missing_lab_files()
    )

    if absent:
        print("Nedostaju potrebni fajlovi:")

        for path in absent:
            print(" -", path.relative_to(ROOT))

    failed = []

    for module in MODULES:
        try:
            import_module(module)

        except Exception as exc:
            failed.append(module)
            print(f"Neuspjesno ucitavanje {module}: {exc}")

    if absent or failed:
        print("\nProvjera nije prosla.")
        print("Provjeri outputs i install.bat.")
        return 1

    print(
        "FinTrace: svi potrebni fajlovi i biblioteke su dostupni."
    )

    return 0

if __name__ == "__main__":
    sys.exit(main())