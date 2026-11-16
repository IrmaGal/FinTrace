import numpy as np
import pandas as pd
import torch
from fingraph.hetero_training import TrainConfig, fit
from fingraph.hetero_final import verify_run, history_flags, metric_row, ranking, export_embeddings, model_from, aggregate
from fingraph.hetero_models import make_model
from test_phase06_training import tiny
import hashlib
from dataclasses import asdict


def test_ablation_and_export(tmp_path):
    torch.manual_seed(7); p=tiny(); cfg=TrainConfig(hidden_dim=16,epochs=2,patience=2)
    path=tmp_path/'ablation'; fit('RATH-Temporal',p,path,cfg,'cpu',memory_ablation=True)
    m=verify_run(path,p,'RATH-Temporal',cfg,True)
    assert m['memory_ablation']
    item={'run_path':str(path),'name':'RATH-Temporal','seed':42,'ablation':True,'config':asdict(cfg),
          'checkpoint_sha256':hashlib.sha256((path/'best.pt').read_bytes()).hexdigest()}
    model,ck,_=model_from(item,p,'cpu')
    assert not model.temporal and model.history_enc is not None
    temporal=make_model('RATH-Temporal',4,d=16)
    assert list(model.state_dict())==list(temporal.state_dict())
    export_embeddings(model,p,'cpu',cfg,ck['threshold'],tmp_path/'emb')
    d=pd.read_csv(tmp_path/'emb'/'all_scores.csv'); assert len(d)==9
    assert d.label_used_for_fit.sum()==4
    flags=history_flags(p); assert len(flags)==9 and set(flags.actor_history)=={'new_only','no_actor'}
    g=pd.DataFrame({'txId':['1','2','3'],'y':[1,0,-1],'logit':[2.,1.,3.],'score':[.9,.7,.95]})
    r=metric_row(g,.8); assert r['tp']==1 and r['fp']==0
    assert ranking(g)[0]['unknown']==1
    assert np.isnan(metric_row(g[g.y==0],.8)['pr_auc'])
