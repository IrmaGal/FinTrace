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


# ----------------------------------------------------------------------------- phase B
from fingraph.network_discovery import (allocate_budget, leiden_partition_step, rank_transactions,
                                        score_only_global, score_only_per_step, select_leiden,
                                        step_projection)
from fingraph.network_evaluation import evaluate_selection


def fake_scores():
    # tx 0,1 in step 1; tx 2,3 in step 2; tx 4 in step 3
    return pd.DataFrame({"tx_global": [0, 1, 2, 3, 4], "step": [1, 1, 2, 2, 3],
                         "logit": [0.5, 2.0, 2.0, -1.0, 3.0]})


def test_allocate_budget_sums_and_minimum():
    a = allocate_budget({35: 100, 36: 300}, 100, min_per_step=5)
    assert a == {35: 28, 36: 72} and sum(a.values()) == 100
    assert allocate_budget({35: 100, 36: 300}, 100, 5) == a            # deterministic
    tiny = allocate_budget({1: 2, 2: 2000}, 10, min_per_step=5)         # B < base*steps -> base = B//steps
    assert tiny[1] == 2 and sum(tiny.values()) == 10


def test_ranking_uses_logit_and_stable_ties():
    r = rank_transactions(fake_scores())
    assert r.tx_global.tolist() == [4, 1, 2, 0, 3]                      # tie 1 vs 2 -> smaller tx_global first
    g = score_only_global(fake_scores(), [1, 2], B=3)
    assert g.tx_global.tolist() == [1, 2, 0] and g.tx_global.is_unique
    p = score_only_per_step(fake_scores(), [1, 2], {1: 1, 2: 2})
    assert p.groupby("target_step").size().to_dict() == {1: 1, 2: 2}


def test_projection_merges_roles_and_weights(export):
    p = step_projection(export, 1)
    # tx0-tx1 share two addresses (weight 1 each) plus a direct TT edge (weight 1)
    assert p["rows"].tolist() == [0] and p["cols"].tolist() == [1] and p["w"].tolist() == [3.0]
    p2 = step_projection(export, 2)
    assert p2["w"].tolist() == [1.0]                                    # addresses touch one tx -> only TT
    hub = step_projection(export, 1, hub_cap=1)                         # both addresses are 'hubs' -> skipped
    assert hub["w"].tolist() == [1.0] and hub["stats"]["hub_addresses_skipped"] == 2
    empty = step_projection(export, 3)                                  # no edges at all
    assert len(empty["w"]) == 0


def test_leiden_selection_respects_budget_and_is_deterministic(export):
    pytest.importorskip("igraph")
    parts = {t: leiden_partition_step(export, t, seed=1) for t in (1, 2, 3)}
    assert len(parts[3]["membership"]) == 1                             # no-edge step: singleton
    s = fake_scores()
    alloc = {1: 1, 2: 1, 3: 1}
    a = select_leiden(parts, s, alloc)
    b = select_leiden(parts, s, alloc)
    assert a.equals(b) and a.tx_global.is_unique and a.groupby("target_step").size().eq(1).all()
    assert a.set_index("target_step").tx_global.to_dict() == {1: 1, 2: 2, 3: 4}   # highest logit per step


def test_evaluation_unknown_and_empty_labeled():
    labels = pd.DataFrame({"tx_global": [0, 1, 2, 3, 4], "step": [1, 1, 2, 2, 3], "y": [1, 0, -1, 0, 1]})
    sel = pd.DataFrame({"tx_global": [0, 1, 2], "step": [1, 1, 2], "target_step": [1, 1, 2]})
    r = evaluate_selection(sel, labels, [1, 2])
    assert (r["illicit"], r["licit"], r["unknown"]) == (1, 1, 1)
    assert r["recall_known_illicit"] == 1.0 and r["precision_labeled"] == 0.5   # unknown is not a false positive
    only_unknown = sel[sel.tx_global == 2]
    r2 = evaluate_selection(only_unknown, labels, [2])
    assert np.isnan(r2["precision_labeled"]) and r2["unknown"] == 1
    dup = pd.concat([sel, sel])
    assert evaluate_selection(dup, labels, [1, 2])["reviewed"] == 3             # overlaps counted once
    ctx = pd.DataFrame({"tx_global": [0, 2], "step": [1, 2], "target_step": [2, 2]})
    assert evaluate_selection(ctx, labels, [2])["earlier_context_share"] == 0.5


# ----------------------------------------------------------------------------- phase C
from scipy import sparse as _sp
from fingraph.network_fintrace import (FinTraceConfig, build_subgraphs, network_score,
                                       select_fintrace, step_context)


def mk_ctx(logit, tt_edges=(), addr_edges=(), step=1):
    logit = np.asarray(logit, dtype=float); n = len(logit)

    def adj(edges):
        r = [a for a, b in edges] + [b for a, b in edges]; c = [b for a, b in edges] + [a for a, b in edges]
        return _sp.csr_matrix((np.ones(len(r), dtype=np.int8), (r, c)), shape=(n, n))
    return {"step": step, "tx": np.arange(n) + 100, "logit": logit,
            "pct": pd.Series(logit).rank(pct=True).to_numpy(), "Z": np.ones((n, 4)) / 2.0,
            "tt": adj(tt_edges), "addr": adj(addr_edges)}


def test_step_context_on_export(export):
    c = step_context(export, "RATH-Temporal", 1)
    assert c["tx"].tolist() == [0, 1]
    assert c["tt"].nnz == 2 and c["addr"].nnz == 2                      # symmetric 0-1 via TT and via addresses
    assert np.allclose(np.linalg.norm(c["Z"], axis=1), 1.0)
    assert step_context(export, "GraphSAGE", 3)["addr"].nnz == 0         # step without edges


def test_expansion_hop_limit_and_order():
    chain = mk_ctx([5, 0, 0, 0], tt_edges=[(0, 1), (1, 2), (2, 3)])
    s = build_subgraphs(chain, FinTraceConfig(max_size=10, max_hops=2), n_seeds=1)[0]
    assert s["members"] == [0, 1, 2] and s["hops"] == [0, 1, 2]          # node 3 would be hop 3
    s1 = build_subgraphs(chain, FinTraceConfig(max_size=10, max_hops=1), n_seeds=1)[0]
    assert s1["members"] == [0, 1]
    # reachability through a shared address counts as one hop too
    viaaddr = mk_ctx([5, 0], addr_edges=[(0, 1)])
    assert build_subgraphs(viaaddr, FinTraceConfig(max_size=5), 1)[0]["members"] == [0, 1]


def test_seed_dedup_and_disjoint_subgraphs():
    c = mk_ctx([5, 4, 3, 1], tt_edges=[(0, 1), (2, 3)])
    subs = build_subgraphs(c, FinTraceConfig(max_size=2), n_seeds=5)
    assert [s["seed"] for s in subs] == [0, 2]                           # seed 1 skipped: already in seed 0's subgraph
    allm = [m for s in subs for m in s["members"]]
    assert len(allm) == len(set(allm)) == 4


def test_neighbor_cap_limits_hub_fanout():
    n = 101
    star = mk_ctx(np.r_[10.0, np.linspace(0, 1, n - 1)], tt_edges=[(0, i) for i in range(1, n)])
    s = build_subgraphs(star, FinTraceConfig(max_size=200, neighbor_cap=5), 1)[0]
    assert len(s["members"]) == 6 and s["members"][0] == 0


def test_priority_prefers_riskier_neighbour_and_direct_links():
    c = mk_ctx([9, 0.0, 3.0], tt_edges=[(0, 1)], addr_edges=[(0, 2)])
    s = build_subgraphs(c, FinTraceConfig(max_size=2, w_risk=1.0, w_sim=0.0, w_link=0.0), 1)[0]
    assert s["members"] == [0, 2]                                        # risk decides
    s = build_subgraphs(c, FinTraceConfig(max_size=2, w_risk=0.0, w_sim=0.0, w_link=1.0), 1)[0]
    assert s["members"] == [0, 1]                                        # direct TT beats shared-address-only


def test_network_score_is_size_normalised():
    assert network_score(np.array([2.0]), median=0.0, top_m=3) == pytest.approx(2.0 / 3)
    assert network_score(np.array([2.0, 2.0, 2.0, -9.0]), 0.0, 3) == pytest.approx(2.0)


def test_select_fintrace_budget_fill_and_determinism():
    ctxs = {1: mk_ctx([5, 4, 3, 2, 1, 0], tt_edges=[(0, 1)], step=1)}
    cfg = FinTraceConfig(seed_fraction=0.2, max_size=2)
    a = select_fintrace(ctxs, {1: 4}, cfg)
    b = select_fintrace(ctxs, {1: 4}, cfg)
    assert a.equals(b) and len(a) == 4 and a.tx_global.is_unique
    assert a.source.tolist() == ["subgraph", "subgraph", "fill", "fill"]  # 1 seed x 2 members, then fill by logit
    assert a.tx_global.tolist() == [100, 101, 102, 103]
    assert set(a.columns) >= {"tx_global", "step", "target_step", "rank", "source"}


# ----------------------------------------------------------------------------- phase D
from fingraph.network_evaluation import evaluate_period_selections, extra_unique_illicit
from fingraph.network_report import choose_panels, network_edges, network_tables, step_edge_tables
from fingraph.network_synthetic import make_synthetic, recovery_metrics, run_methods


def test_synthetic_structure_and_determinism():
    s = make_synthetic(0, n_bg=200, motif_size=6, copies=2)
    assert s["n"] == 200 + 4 * 2 * 6
    assert {m["kind"]: len(m["edges"]) for m in s["motifs"]} == {"chain": 5, "fan_in": 5, "fan_out": 5, "cycle": 6}
    nodes = [v for m in s["motifs"] for v in m["nodes"]]
    assert len(nodes) == len(set(nodes))
    assert np.array_equal(s["ctx"]["logit"], make_synthetic(0, n_bg=200, motif_size=6, copies=2)["ctx"]["logit"])


def test_recovery_metrics_perfect_empty_partial():
    s = make_synthetic(1, n_bg=200, motif_size=6, copies=1, attach_prob=0.0)
    allm = [v for m in s["motifs"] for v in m["nodes"]]
    r = recovery_metrics(s, allm)
    assert r["node_precision"] == 1 and r["node_recall"] == 1 and r["edge_recall"] == 1
    assert r["recovery_rate"] == 1 and r["mean_best_iou"] == pytest.approx(1.0)
    r0 = recovery_metrics(s, [0, 1, 2])                                   # background only
    assert r0["node_recall"] == 0 and r0["recovery_rate"] == 0 and r0["mean_best_iou"] == 0
    chain = [m for m in s["motifs"] if m["kind"] == "chain"][0]["nodes"]
    rp = recovery_metrics(s, chain[:3])                                    # half of one chain, nothing extra
    assert rp["recovery_rate"] == 0 and rp["mean_best_iou"] == pytest.approx(0.5 / 4) and rp["mean_extra_nodes"] == 0


def test_synthetic_methods_respect_budget():
    pytest.importorskip("igraph")
    s = make_synthetic(2, n_bg=200, motif_size=6, copies=1)
    cfg = FinTraceConfig(max_size=6)
    out = run_methods(s, 36, cfg)
    assert set(out) == {"score_only", "leiden", "fintrace"}
    for ids in out.values():
        assert len(ids) == 36 and len(set(ids.tolist())) == 36
    assert all(np.array_equal(out[k], run_methods(s, 36, cfg)[k]) for k in out)


def test_network_tables_keep_roles_and_direction(export):
    sel = pd.DataFrame({"tx_global": [0, 1], "step": [1, 1], "target_step": [1, 1], "rank": [1, 2],
                        "network_id": ["1_0", "1_0"], "network_risk": [1.0, 1.0], "network_size": [2, 2],
                        "method": "m", "model": "x"})
    nets, members, edges = network_tables(export, sel)
    assert len(nets) == 1 and nets["size"].iloc[0] == 2
    assert edges.relation.value_counts().to_dict() == {"inp": 2, "out": 2, "tt": 1}
    tt = edges[edges.relation == "tt"].iloc[0]
    assert (tt.source_id, tt.destination_id) == (0, 1)                     # direction preserved
    assert set(edges[edges.relation == "inp"].source_type) == {"addr"}
    assert set(edges[edges.relation == "out"].destination_type) == {"addr"}
    assert (members.node_type == "addr").sum() == 2 and (members.node_type == "tx").sum() == 2
    single = network_edges(step_edge_tables(export, 1), [0])               # one member: no address shared by >=2 TX
    assert len(single) == 0


def test_choose_panels_fixed_rule():
    nets = pd.DataFrame({"network_id": list("abcde"), "risk": [5, 4, 3, 2, 1], "size": [4] * 5,
                         "n_illicit": [0, 3, 0, 0, 1], "n_licit": [0, 0, 2, 5, 0]})
    assert [nid for _, nid in choose_panels(nets)] == ["a", "b", "c", "e", "d"]
    assert choose_panels(nets.iloc[0:0]) == []


def test_period_evaluation_and_extra_illicit():
    labels = pd.DataFrame({"tx_global": range(5), "step": [1, 1, 2, 2, 3], "y": [1, 0, -1, 0, 1]})
    sel = pd.DataFrame({"selection_period": "1-2", "method": "m", "model": "x", "budget": 3,
                        "tx_global": [0, 1, 2], "step": [1, 1, 2], "target_step": [1, 1, 2]})
    r = evaluate_period_selections(sel, labels, {"1-2": [1, 2]})
    assert r.scope.tolist() == ["period", "step", "step"] and r.illicit.tolist() == [1, 1, 0]
    a = pd.DataFrame({"tx_global": [0, 4]}); b = pd.DataFrame({"tx_global": [0, 1]})
    assert extra_unique_illicit(a, b, labels) == {"only_a": 1, "only_b": 0, "both": 1}
