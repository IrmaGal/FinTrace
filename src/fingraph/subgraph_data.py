"""Experiment 8, phase A: lightweight input audit (no training, no model code).

Experiment 6 exports were already audited in Experiment 7 (36 checks). This phase does NOT repeat that.
It only answers: "is everything Experiment 8 needs still there, unchanged, and reproducible?"

  1. required Exp6 export files and Exp7 outputs exist on Drive,
  2. the stored Exp7 audit passed, and file sizes of the export still equal the sizes recorded then,
  3. the Leiden partition on the Exp7 development steps is reproduced with the Exp7 settings,
  4. known-label counts per period match the numbers already known (labels used for counting only),
  5. the Python environment has what phase B needs.

All paths are parameters (`drive_root`, `out_dir`); nothing is hard-coded to Colab.
"""

from __future__ import annotations

import json
import platform
import sys
import zipfile
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from .network_data import EXPECTED, MODELS, load_labels

PERIODS = {"1-34": (1, 34), "35-41": (35, 41), "42": (42, 42), "43-49": (43, 49)}
# Known from Exp7 (README / budget tables): illicit transactions per period and over all steps.
EXPECTED_ILLICIT = {"1-34": 3462, "35-41": 675, "42": 239, "43-49": 169}
EXPECTED_TOTALS = {"illicit": 4545, "licit": 42019, "unknown": 157205}

# Leiden stats that do not depend on igraph (must match exactly) vs those that do (soft: igraph version).
LEIDEN_HARD = ("n_tx", "n_edges", "hub_addresses_skipped")
LEIDEN_SOFT = ("n_communities", "largest_community", "singleton_communities")

EXP7_FILES = (
    "A_audit/phase07_A_export_audit.zip",
    "B_baselines/config.json",
    "B_baselines/leiden_partition_stats.csv",
    "B_baselines/selections.csv",
    "B_baselines/budget_metrics.csv",
    "C_fintrace/locked_protocol.json",
    "D_final/budget_metrics.csv",
    "D_final/selections_D.csv",
    "D_final/candidate_networks.csv",
)
HARD_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "igraph")
SOFT_PACKAGES = ("torch", "torch-geometric", "matplotlib")


# ----------------------------------------------------------------------------- paths / presence

def export_root(drive_root) -> Path:
    return Path(drive_root) / "outputs" / "phase06" / "final_C6_C9" / "exp07_exports"


def exp7_root(drive_root) -> Path:
    return Path(drive_root) / "outputs" / "phase07"


def required_files(drive_root) -> list:
    """Absolute paths of the files Experiment 8 depends on."""
    ex, e7 = export_root(drive_root), exp7_root(drive_root)
    files = [ex / "manifest.json", ex / "graph" / "labels_evaluation_only.csv"]
    files += [ex / "graph" / f"step_{s:02d}.npz" for s in range(1, EXPECTED["steps"] + 1)]
    files += [ex / m / "all_scores.csv" for m in MODELS]
    files += [e7 / f for f in EXP7_FILES]
    return files


def missing_files(drive_root) -> list:
    return [str(p) for p in required_files(drive_root) if not p.is_file()]


# ----------------------------------------------------------------------------- Exp7 audit / sizes

def read_exp7_audit(zip_path) -> dict:
    """audit.json from phase07_A_export_audit.zip: passed flag, checks, recorded file sizes."""
    with zipfile.ZipFile(zip_path) as z:
        return json.loads(z.read("audit.json"))


def current_sizes(root) -> dict:
    """Same format Exp7 stored: relative path -> size in bytes, for every file under `root`."""
    root = Path(root)
    return {str(p.relative_to(root)): p.stat().st_size for p in sorted(root.rglob("*")) if p.is_file()}


def compare_sizes(old: dict, new: dict) -> dict:
    """Files recorded earlier that vanished or changed size; files that are new (informational)."""
    return {"missing": sorted(k for k in old if k not in new),
            "changed": sorted(k for k in old if k in new and old[k] != new[k]),
            "extra": sorted(k for k in new if k not in old)}


# ----------------------------------------------------------------------------- labels (counting only)

def label_counts_by_period(labels: pd.DataFrame, periods: dict | None = None) -> pd.DataFrame:
    """Illicit / licit / unknown counts per period. y: 1 illicit, 0 licit, -1 unknown (not a negative)."""
    rows = []
    for name, (a, b) in (periods or PERIODS).items():
        d = labels[(labels.step >= a) & (labels.step <= b)]
        i, l, u = int((d.y == 1).sum()), int((d.y == 0).sum()), int((d.y == -1).sum())
        rows.append({"period": name, "n_tx": len(d), "illicit": i, "licit": l, "unknown": u,
                     "labeled_share": (i + l) / len(d) if len(d) else float("nan"),
                     "illicit_share_of_known": i / (i + l) if (i + l) else float("nan")})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- Leiden reproduction

def leiden_reproduction(exports, exp7_dir, partition_fn=None, steps=None) -> pd.DataFrame:
    """Re-run Leiden with the Exp7 settings (B_baselines/config.json) and compare with the stored stats.

    `partition_fn(exports, step, hub_cap, resolution, seed)` must return {'stats': {...}}; it defaults to
    the Exp7 function (needs igraph) and is injectable so the comparison itself can be unit-tested.
    """
    if partition_fn is None:
        from .network_discovery import leiden_partition_step as partition_fn
    exp7_dir = Path(exp7_dir)
    cfg = json.loads((exp7_dir / "B_baselines" / "config.json").read_text())
    old = pd.read_csv(exp7_dir / "B_baselines" / "leiden_partition_stats.csv").set_index("step")
    rows = []
    for s in (list(steps) if steps is not None else [int(x) for x in old.index]):
        new = partition_fn(exports, s, cfg["hub_cap"], cfg["resolution"], cfg["leiden_seed"])["stats"]
        for col in LEIDEN_HARD + LEIDEN_SOFT:
            o, n = int(old.loc[s, col]), int(new[col])
            rows.append({"step": s, "stat": col, "exp7": o, "now": n, "match": o == n,
                         "hard": col in LEIDEN_HARD})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- environment

def environment_info() -> dict:
    def ver(pkg):
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "packages": {p: ver(p) for p in HARD_PACKAGES + SOFT_PACKAGES}}


# ----------------------------------------------------------------------------- orchestration

def _add(checks: list, name: str, ok: bool, detail="", hard: bool = True) -> bool:
    checks.append({"check": name, "passed": bool(ok), "severity": "hard" if hard else "soft",
                   "detail": str(detail)})
    return bool(ok)


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _finish(checks: list, parts: dict, out_dir: Path) -> dict:
    """Write input_audit.json, small CSVs and phase08_A_input_audit.zip. Passed = all HARD checks pass."""
    passed = all(c["passed"] for c in checks if c["severity"] == "hard")
    audit = {"passed": passed, "checks": checks, **{k: v for k, v in parts.items() if not isinstance(v, pd.DataFrame)}}
    (out_dir / "input_audit.json").write_text(json.dumps(audit, indent=2, default=_jsonable))
    pd.DataFrame(checks).to_csv(out_dir / "checks.csv", index=False)
    names = ["input_audit.json", "checks.csv"]
    for key, fname in (("label_counts", "label_counts_by_period.csv"), ("leiden", "leiden_reproduction.csv")):
        if isinstance(parts.get(key), pd.DataFrame):
            parts[key].to_csv(out_dir / fname, index=False)
            names.append(fname)
    zpath = out_dir / "phase08_A_input_audit.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.write(out_dir / n, n)
    return {"passed": passed, "checks": pd.DataFrame(checks), "zip": zpath,
            **{k: v for k, v in parts.items() if isinstance(v, pd.DataFrame)}}


def run_phase_a(drive_root, out_dir, partition_fn=None, leiden_steps=None,
                expected_illicit=None, expected_totals=None) -> dict:
    """Run all phase A checks. Stops early (but still writes the report) if required files are missing."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    expected_illicit = EXPECTED_ILLICIT if expected_illicit is None else expected_illicit
    expected_totals = EXPECTED_TOTALS if expected_totals is None else expected_totals
    ex, e7 = export_root(drive_root), exp7_root(drive_root)
    checks, parts = [], {"drive_root": str(drive_root), "environment": environment_info()}

    # 5. environment (first: cheap, and phase B needs igraph/scipy)
    for pkg in HARD_PACKAGES:
        _add(checks, f"package {pkg}", parts["environment"]["packages"][pkg] is not None,
             parts["environment"]["packages"][pkg])
    for pkg in SOFT_PACKAGES:
        _add(checks, f"package {pkg} (needed from phase C)", parts["environment"]["packages"][pkg] is not None,
             parts["environment"]["packages"][pkg], hard=False)

    # 1. required files
    missing = missing_files(drive_root)
    _add(checks, "required Exp6 export + Exp7 output files present", not missing,
         "all present" if not missing else f"{len(missing)} missing, first: {missing[:5]}")
    if missing:
        parts["missing_files"] = missing
        return _finish(checks, parts, out_dir)

    # 2. Exp7 audit and unchanged export
    old = read_exp7_audit(e7 / "A_audit" / "phase07_A_export_audit.zip")
    n_pass = sum(bool(c["passed"]) for c in old.get("checks", []))
    _add(checks, "stored Exp7 export audit passed", old.get("passed") is True and len(old["checks"]) > 0,
         f"{n_pass}/{len(old.get('checks', []))} checks")
    diff = compare_sizes(old.get("sizes", {}), current_sizes(ex))
    _add(checks, "export files unchanged since Exp7 audit (sizes)", not diff["missing"] and not diff["changed"],
         f"missing {diff['missing'][:3]}, changed {diff['changed'][:3]}")
    _add(checks, "no extra files in export folder", not diff["extra"], diff["extra"][:5], hard=False)
    parts["size_diff"] = diff
    parts["exp7_seed42_test_ap"] = old.get("seed42_test_ap")

    # Exp7 inventory (information for phase B; the locked protocol is recorded, never changed)
    try:
        parts["exp7_locked_protocol"] = json.loads((e7 / "C_fintrace" / "locked_protocol.json").read_text())
        _add(checks, "Exp7 locked_protocol.json readable", True)
    except Exception as e:  # noqa: BLE001 - report any parse problem as a failed check
        _add(checks, "Exp7 locked_protocol.json readable", False, e)
    cand = pd.read_csv(e7 / "D_final" / "candidate_networks.csv")
    parts["exp7_candidate_networks"] = {"rows": len(cand), "columns": list(cand.columns),
                                        "n_unique_ids": int(cand["network_id"].nunique()) if "network_id" in cand else None}

    # 4. label counts (counting only; labels are not used for anything else in phase A)
    labels = load_labels(ex)
    counts = label_counts_by_period(labels)
    parts["label_counts"] = counts
    got = dict(zip(counts.period, counts.illicit))
    _add(checks, "illicit counts per period match known values", got == expected_illicit, f"{got} vs {expected_illicit}")
    tot = {"illicit": int((labels.y == 1).sum()), "licit": int((labels.y == 0).sum()), "unknown": int((labels.y == -1).sum())}
    _add(checks, "total illicit/licit/unknown match known values", tot == expected_totals, f"{tot} vs {expected_totals}")

    # 3. Leiden reproduction on the Exp7 development steps
    try:
        lr = leiden_reproduction(ex, e7, partition_fn, leiden_steps)
        parts["leiden"] = lr
        bad_hard, bad_soft = lr[lr.hard & ~lr.match], lr[~lr.hard & ~lr.match]
        _add(checks, "Leiden: projection (n_tx, n_edges, hubs skipped) reproduced", bad_hard.empty,
             f"{len(bad_hard)} mismatches over {lr.step.nunique()} steps")
        _add(checks, "Leiden: communities (count, largest, singletons) reproduced", bad_soft.empty,
             f"{len(bad_soft)} mismatches (igraph version can change Leiden)", hard=False)
    except ImportError as e:
        _add(checks, "Leiden reproduction ran", False, f"missing package: {e}")
    return _finish(checks, parts, out_dir)
