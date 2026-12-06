"""Experiment 7, phase A: loader and audit for the `exp07_exports` folder (no torch, no training).

Local indices in `step_XX.npz` are always mapped to global IDs via `tx_global` / `addr_global`.
TX and address ID spaces are kept separate. Labels are read only through `load_labels` (evaluation).
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("GraphSAGE", "HeteroGraphSAGE", "RATH-Temporal")
HETERO_MODELS = ("HeteroGraphSAGE", "RATH-Temporal")
EXPECTED = {"n_tx": 203_769, "n_addr": 822_942, "tt": 234_355, "inp": 477_117,
            "out": 837_124, "steps": 49, "no_actor_tx": 965, "dim": 64}
# Regression reference from the handoff: RATH seed42, test 42-49 AP (known labels only).
RATH_SEED42_TEST_AP = 0.578133


def step_name(step: int) -> str:
    return f"step_{step:02d}.npz"


@dataclass
class StepGraph:
    step: int
    tx: np.ndarray          # global TX IDs (local index -> global)
    addr: np.ndarray        # global address IDs
    tt_src: np.ndarray      # global TX
    tt_dst: np.ndarray
    in_addr: np.ndarray     # input: address -> TX
    in_tx: np.ndarray
    out_tx: np.ndarray      # output: TX -> address
    out_addr: np.ndarray


def load_graph_step(root, step: int) -> StepGraph:
    with np.load(Path(root) / "graph" / step_name(step), allow_pickle=False) as g:
        tx, addr = g["tx_global"], g["addr_global"]
        tt, inp, out = g["tt"], g["inp"], g["out"]
        return StepGraph(step, tx, addr, tx[tt[0]], tx[tt[1]], addr[inp[0]], tx[inp[1]],
                         tx[out[0]], addr[out[1]])


def load_model_step(root, model: str, step: int) -> dict:
    with np.load(Path(root) / model / step_name(step), allow_pickle=False) as m:
        return {k: m[k] for k in m.files}


def load_labels(root) -> pd.DataFrame:
    """Evaluation ONLY, after rankings/candidates are frozen."""
    return pd.read_csv(Path(root) / "graph" / "labels_evaluation_only.csv")


def sha256(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _check(checks: list, name: str, ok: bool, detail="") -> bool:
    checks.append({"check": name, "passed": bool(ok), "detail": str(detail)})
    return bool(ok)


def _graph_checks(root: Path, steps, expected, checks):
    tx_all, addr_all, totals = [], [], {"tt": 0, "inp": 0, "out": 0}
    has_actor, per_step = [], []
    n_tx_ids = len(pd.read_csv(root / "graph" / "tx_ids.csv", dtype={"txId": str}))
    n_addr_ids = len(pd.read_csv(root / "graph" / "address_ids.csv", dtype={"address": str}))
    bounds_ok = True
    for s in steps:
        with np.load(root / "graph" / step_name(s), allow_pickle=False) as g:
            tx, addr = g["tx_global"], g["addr_global"]
            tt, inp, out = g["tt"], g["inp"], g["out"]
            for arr, a_n, b_n in ((tt, len(tx), len(tx)), (inp, len(addr), len(tx)), (out, len(tx), len(addr))):
                if arr.ndim != 2 or arr.shape[0] != 2:
                    bounds_ok = False
                elif arr.size and (arr[0].min() < 0 or arr[1].min() < 0 or arr[0].max() >= a_n or arr[1].max() >= b_n):
                    bounds_ok = False
            touched = np.zeros(len(tx), bool)
            touched[inp[1]] = True
            touched[out[0]] = True
            has_actor.append(tx[touched])
            tx_all.append(tx)
            addr_all.append(addr)
            for k, a in (("tt", tt), ("inp", inp), ("out", out)):
                totals[k] += a.shape[1]
            per_step.append({"step": s, "n_tx": len(tx), "n_addr": len(addr), "tt": tt.shape[1],
                             "inp": inp.shape[1], "out": out.shape[1]})
    tx_cat = np.concatenate(tx_all)
    _check(checks, "tx_global unique across steps", len(np.unique(tx_cat)) == len(tx_cat))
    _check(checks, "n_tx", len(tx_cat) == expected["n_tx"] == n_tx_ids, f"{len(tx_cat)} / ids {n_tx_ids}")
    uniq_addr = len(np.unique(np.concatenate(addr_all)))
    _check(checks, "n_addr unique", uniq_addr == expected["n_addr"] == n_addr_ids, f"{uniq_addr} / ids {n_addr_ids}")
    _check(checks, "edge indices within local bounds", bounds_ok)
    for k in ("tt", "inp", "out"):
        _check(checks, f"edge total {k}", totals[k] == expected[k], totals[k])
    no_actor = len(tx_cat) - len(np.unique(np.concatenate(has_actor)))
    _check(checks, "TX without Actors", no_actor == expected["no_actor_tx"], no_actor)
    return pd.DataFrame(per_step), tx_cat


def _ap(df: pd.DataFrame) -> float:
    from sklearn.metrics import average_precision_score
    k = df[df.y.isin([0, 1])]
    if k.y.nunique() < 2:  # nothing to score (e.g. tiny test exports without steps >= 42)
        return float("nan")
    return float(average_precision_score(k.y, k.logit))  # AP depends only on ranking; logit orders the same as score


def audit_exports(root, expected=None, check_hash=True) -> dict:
    """Returns {'passed': bool, 'checks': [...], 'per_step': DataFrame, 'sizes': {...}}."""
    root, expected = Path(root), {**EXPECTED, **(expected or {})}
    checks: list = []
    steps = range(1, expected["steps"] + 1)

    mpath = root / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
    _check(checks, "manifest exists", bool(manifest))
    _check(checks, "prefix_check == passed", manifest.get("prefix_check") == "passed", manifest.get("prefix_check"))
    ex = manifest.get("exports", [])
    _check(checks, "manifest: 3 models, seed 42",
           sorted(e.get("name") for e in ex) == sorted(MODELS) and all(e.get("seed") == 42 for e in ex))

    files_ok = all((root / "graph" / step_name(s)).exists() for s in steps)
    for m in MODELS:
        files_ok &= all((root / m / step_name(s)).exists() for s in steps)
        files_ok &= (root / m / "all_scores.csv").exists() and (root / m / "best.pt").exists()
    for f in ("tx_ids.csv", "address_ids.csv", "labels_evaluation_only.csv", "preprocessor.joblib"):
        files_ok &= (root / "graph" / f).exists()
    _check(checks, "all files present (49 graph + 3x49 model NPZ, CSV, best.pt)", files_ok)
    if not files_ok:  # no point continuing; stop here (handoff section 7.5)
        return {"passed": False, "checks": checks, "per_step": pd.DataFrame(), "sizes": {}}

    if check_hash:
        for e in ex:  # relative path from the current root, not the absolute path in the manifest
            _check(checks, f"SHA-256 best.pt {e['name']}",
                   sha256(root / e["name"] / "best.pt") == e.get("checkpoint_sha256"))

    per_step, tx_cat = _graph_checks(root, steps, expected, checks)
    labels = load_labels(root)
    _check(checks, "labels cover all TX once", len(labels) == expected["n_tx"] and labels.tx_global.is_unique)
    _check(checks, "labels in {-1,0,1}", labels.y.isin([-1, 0, 1]).all())

    ap = {}
    for m in MODELS:
        ok_align = ok_dim = ok_fin = True
        frames = []
        for s in steps:
            with np.load(root / "graph" / step_name(s), allow_pickle=False) as g:
                tx, addr = g["tx_global"], g["addr_global"]
            z = load_model_step(root, m, s)
            ok_align &= np.array_equal(z["tx_global"], tx)
            ok_dim &= z["tx_z"].shape == (len(tx), expected["dim"])
            ok_fin &= all(np.isfinite(v).all() for v in z.values())
            if m in HETERO_MODELS:
                ok_align &= np.array_equal(z["addr_global"], addr)
                ok_dim &= z["addr_z"].shape == (len(addr), expected["dim"])
            elif "addr_z" in z:
                ok_dim = False
            frames.append(pd.DataFrame({"tx_global": z["tx_global"], "step": s, "logit": z["logit"], "score": z["score"]}))
        npz = pd.concat(frames, ignore_index=True)
        _check(checks, f"{m}: graph/embedding ID alignment", ok_align)
        _check(checks, f"{m}: 64-dim embeddings", ok_dim)
        _check(checks, f"{m}: all values finite", ok_fin)
        csv = pd.read_csv(root / m / "all_scores.csv", dtype={"txId": str})
        _check(checks, f"{m}: all_scores.csv rows", len(csv) == expected["n_tx"], len(csv))
        mg = npz.merge(csv, on=["tx_global", "step"], suffixes=("", "_csv"), validate="one_to_one")
        _check(checks, f"{m}: all_scores.csv == NPZ",
               len(mg) == len(npz) and np.allclose(mg.logit, mg.logit_csv, atol=1e-5)
               and np.allclose(mg.score, mg.score_csv, atol=1e-5))
        _check(checks, f"{m}: per-step counts match graph",
               (npz.groupby("step").size().reindex(list(steps)).to_numpy() == per_step.n_tx.to_numpy()).all())
        test = npz.merge(labels, on=["tx_global", "step"], validate="one_to_one")
        test = test[test.step >= 42]
        ap[m] = _ap(test)
    ref = expected.get("rath_ap", RATH_SEED42_TEST_AP)
    if ref is not None:
        _check(checks, "RATH seed42 test AP regression (|diff|<1e-4)",
               abs(ap["RATH-Temporal"] - ref) < 1e-4, f"{ap['RATH-Temporal']:.6f} vs {ref}")
    sizes = {str(p.relative_to(root)): p.stat().st_size for p in sorted(root.rglob("*")) if p.is_file()}
    return {"passed": all(c["passed"] for c in checks), "checks": checks, "per_step": per_step,
            "sizes": sizes, "seed42_test_ap": ap, "manifest": manifest}


def write_audit_zip(result: dict, out_dir) -> Path:
    """Short `phase07_A_export_audit.zip`: manifest, checks, sizes, counts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit.json").write_text(json.dumps(
        {k: result[k] for k in ("passed", "checks", "sizes", "seed42_test_ap") if k in result}, indent=2))
    result["per_step"].to_csv(out_dir / "per_step_counts.csv", index=False)
    (out_dir / "manifest_copy.json").write_text(json.dumps(result.get("manifest", {}), indent=2))
    zpath = out_dir / "phase07_A_export_audit.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for n in ("audit.json", "per_step_counts.csv", "manifest_copy.json"):
            z.write(out_dir / n, n)
    return zpath
