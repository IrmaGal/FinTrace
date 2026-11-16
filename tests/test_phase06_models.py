import pandas as pd
import torch
import importlib.util
import pytest
from fingraph.hetero_models import GRAPH_SAGE_FINAL
from fingraph.hetero_temporal import NAMED, prepare, check_prefix, Snapshot
from fingraph.hetero_models import MODELS, make_model, MemoryBank


def test_models(tmp_path):
    raw=tmp_path/'data/raw'; raw.mkdir(parents=True)
    features={'txId':['1','2','3','4','5'],'Time step':[1,1,2,2,3]}
    features.update({c:[1.,2.,3.,4.,5.] for c in [*[f"Local_feature_{i}" for i in range(1,94)], *[f"Aggregate_feature_{i}" for i in range(1,73)]]})
    features.update({c:[1.,None,2.,3.,4.] for c in ["in_txs_degree","out_txs_degree",*NAMED]})
    tables={
        'txs_features.csv':features,
        'txs_classes.csv':{'txId':['1','2','3','4','5'],'class':[1,2,1,3,2]},
        'txs_edgelist.csv':{'txId1':['1','3'],'txId2':['2','4']},
        'AddrTx_edgelist.csv':{'input_address':['A','A','C'],'txId':['1','3','5']},
        'TxAddr_edgelist.csv':{'txId':['1','3','5'],'output_address':['B','A','C']},
        'wallets_features.csv':{'address':['A','B','C']},
        'wallets_classes.csv':{'address':['A','B','C'],'class':[1,2,3]},
        'AddrAddr_edgelist.csv':{'input_address':['A','A','C'],'output_address':['B','A','C']}}
    for name,d in tables.items(): pd.DataFrame(d).to_csv(raw/name,index=False)
    p=prepare(tmp_path,1,3); q=prepare(tmp_path,1,2); check_prefix(p,q)
    assert len(p.feature_names)==182
    assert p.audit['no_actor_tx']==2
    assert p.snapshots[2].history[0,-1]==1
    for name in MODELS:
        if name=="GraphSAGE" and importlib.util.find_spec("torch_geometric") is None: continue
        model=make_model(name,len(p.feature_names),d=16,dropout=0.)
        bank=MemoryBank(len(p.addresses),16)
        for s in p.snapshots.values():
            temporal=name=='RATH-Temporal'
            result=model(s,bank.read(s) if temporal else None)
            assert result.logits.shape==(len(s.x),)
            assert torch.isfinite(result.logits).all()
            loss=result.logits.square().mean(); loss.backward()
            assert all(torch.isfinite(a.grad).all() for a in model.parameters() if a.grad is not None)
            if name.startswith('RATH'):
                assert model.gru.weight_ih.grad is not None
                assert model.gru.weight_ih.grad.abs().sum()>0
            if temporal: bank.commit(s,result)
            model.zero_grad()
    # All-address-empty snapshot, including isolated transaction.
    s=p.snapshots[1]; empty=torch.empty((2,0),dtype=torch.long)
    e=Snapshot(1,s.tx_global[:1],s.addr_global[:0],s.x[:1],s.y[:1],s.a[:0],s.history[:0],empty,empty,empty)
    for name in MODELS:
        if name=="GraphSAGE" and importlib.util.find_spec("torch_geometric") is None: continue
        model=make_model(name,len(p.feature_names),d=16)
        prior=torch.empty((0,16)) if name=='RATH-Temporal' else None
        assert torch.isfinite(model(e,prior).logits).all()


def test_large_hyperedge():
    # 1 input, 13107 outputs, one address in both roles.
    n=13107
    s=Snapshot(1,torch.tensor([0]),torch.arange(n),torch.ones(1,15),
        torch.tensor([1]),torch.ones(n,4),torch.zeros(n,6),
        torch.empty((2,0),dtype=torch.long),torch.tensor([[0],[0]]),
        torch.stack([torch.zeros(n,dtype=torch.long),torch.arange(n)]))
    model=make_model('RATH-Temporal',15,d=16,dropout=0.)
    result=model(s,torch.zeros(n,16))
    assert torch.isfinite(result.logits).all()
    result.logits.square().mean().backward()
    assert torch.isfinite(model.pin.key.weight.grad).all()


def test_graphsage_original_pyg():
    pytest.importorskip("torch_geometric")
    from torch_geometric.nn import SAGEConv
    m=make_model("GraphSAGE",182)
    assert isinstance(m.convs[0],SAGEConv)
    assert len(m.convs)==2
    assert m.convs[0].out_channels==64
    assert m.convs[1].out_channels==2
    assert m.dropout==.3
    assert GRAPH_SAGE_FINAL["epochs"]==120
    e=torch.empty((2,0),dtype=torch.long)
    s=Snapshot(1,torch.arange(2),torch.empty(0,dtype=torch.long),torch.randn(2,182),torch.tensor([0,1]),torch.empty(0,4),torch.empty(0,6),e,e,e)
    r=m(s)
    w=torch.tensor([1.,2.])
    ce=torch.nn.functional.cross_entropy(r.class_logits,s.y,weight=w)
    bce=(torch.nn.functional.binary_cross_entropy_with_logits(r.logits,s.y.float(),reduction="none")*w[s.y]).sum()/w[s.y].sum()
    torch.testing.assert_close(ce,bce)
    ce.backward()
