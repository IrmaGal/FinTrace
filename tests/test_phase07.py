import json
import numpy as np
import pandas as pd
import pytest

from fingraph.network_data import (MODELS, HETERO_MODELS, audit_exports, load_graph_step,
                                   sha256, step_name, write_audit_zip)

STEPS = 3
D = 4
# korak 1: tx 0,1 ; korak 2: tx 2,3 ; korak 3: tx 4 (bez Actors)
TX = {1: [0, 1], 2: [2, 3], 3: [4]}
ADDR = {1: [10, 11], 2: [11, 12], 3: []}
TT = {1: [[0], [1]], 2: [[0], [1]], 3: [[], []]}   # local indices
INP = {1: [[0, 1], [0, 1]], 2: [[0], [0]], 3: [[], []]}   # adresa(lok) -> tx(lok)
OUT = {1: [[0, 1], [1, 0]], 2: [[1], [1]], 3: [[], []]}   # tx(lok) -> adresa(lok)
EXPECTED = dict(n_tx=5, n_addr=3, tt=2, inp=3, out=3, steps=STEPS, no_actor_tx=1, dim=D, rath_ap=None)


def build(root):
    (root / "graph").mkdir(parents=True)
    pd.DataFrame({"tx_global": range(5), "txId": [str(1000 + i) for i in range(5)]}).to_csv(root / "graph/tx_ids.csv", index=False)
    pd.DataFrame({"addr_global": [10, 11, 12], "address": ["a10", "a11", "a12"]}).to_csv(root / "graph/address_ids.csv", index=False)
    Y = {0: 1, 1: 0, 2: -1, 3: 0, 4: 1}
    pd.DataFrame([(t, s, Y[t]) for s in TX for t in TX[s]], columns=["tx_global", "step", "y"]).to_csv(
        root / "graph/labels_evaluation_only.csv", index=False)
    (root / "graph/preprocessor.joblib").write_bytes(b"x")
    for s in TX:
        arr = lambda a: np.array(a, dtype=np.int64).reshape(2, -1)
        np.savez_compressed(root / "graph" / step_name(s), tx_global=np.array(TX[s]), addr_global=np.array(ADDR[s], dtype=np.int64),
                            tt=arr(TT[s]), inp=arr(INP[s]), out=arr(OUT[s]))
    ex = []
    for m in MODELS:
        (root / m).mkdir()
        (root / m / "best.pt").write_bytes(m.encode())
        frames = []
        for s in TX:
            n = len(TX[s]); logit = np.linspace(-1, 1, n).astype("float32")
            z = dict(tx_global=np.array(TX[s]), tx_z=np.ones((n, D), "float32"), logit=logit, score=1 / (1 + np.exp(-logit)))
            if m in HETERO_MODELS:
                z.update(addr_global=np.array(ADDR[s], dtype=np.int64), addr_z=np.ones((len(ADDR[s]), D), "float32"))
            np.savez_compressed(root / m / step_name(s), **z)
            frames.append(pd.DataFrame({"tx_global": z["tx_global"], "txId": [str(1000 + i) for i in TX[s]], "step": s,
                                        "score": z["score"], "logit": z["logit"]}))
        pd.concat(frames).to_csv(root / m / "all_scores.csv", index=False)
        ex.append({"name": m, "seed": 42, "checkpoint_sha256": sha256(root / m / "best.pt")})
    (root / "manifest.json").write_text(json.dumps({"prefix_check": "passed", "exports": ex}))


@pytest.fixture
def export(tmp_path):
    build(tmp_path)
    return tmp_path


def failed(res):
    return {c["check"] for c in res["checks"] if not c["passed"]}


def test_local_to_global_and_direction(export):
    g = load_graph_step(export, 2)
    assert g.tt_src.tolist() == [2] and g.tt_dst.tolist() == [3]
    assert g.in_addr.tolist() == [11] and g.in_tx.tolist() == [2]      # adresa -> TX
    assert g.out_tx.tolist() == [3] and g.out_addr.tolist() == [12]    # TX -> adresa


def test_audit_passes_and_zip(export, tmp_path):
    res = audit_exports(export, EXPECTED)
    assert res["passed"], failed(res)
    z = write_audit_zip(res, tmp_path / "out")
    assert z.exists()


def test_detects_bad_hash(export):
    (export / "RATH-Temporal/best.pt").write_bytes(b"tampered")
    assert "SHA-256 best.pt RATH-Temporal" in failed(audit_exports(export, EXPECTED))


def test_detects_out_of_bounds_edge(export):
    p = export / "graph" / step_name(1)
    d = dict(np.load(p)); d["tt"] = np.array([[0], [7]])
    np.savez_compressed(p, **d)
    assert "edge indices within local bounds" in failed(audit_exports(export, EXPECTED))


def test_detects_misaligned_embeddings(export):
    p = export / "GraphSAGE" / step_name(1)
    d = dict(np.load(p)); d["tx_global"] = d["tx_global"][::-1].copy()
    np.savez_compressed(p, **d)
    assert "GraphSAGE: graph/embedding ID alignment" in failed(audit_exports(export, EXPECTED))


def test_detects_nonfinite(export):
    p = export / "RATH-Temporal" / step_name(2)
    d = dict(np.load(p)); d["logit"][0] = np.nan
    np.savez_compressed(p, **d)
    assert "RATH-Temporal: all values finite" in failed(audit_exports(export, EXPECTED))


def test_missing_file_stops_early(export):
    (export / "HeteroGraphSAGE" / step_name(3)).unlink()
    res = audit_exports(export, EXPECTED)
    assert not res["passed"] and res["checks"][-1]["check"].startswith("all files present")
