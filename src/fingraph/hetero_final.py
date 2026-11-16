"""Phase 06 C6-C9: bounded tuning, memory ablation, locked final evaluation."""
from dataclasses import asdict, replace
from pathlib import Path
import gc
import json
import shutil
import zipfile
import hashlib
import numpy as np
import pandas as pd
import torch
import joblib
from .hetero_training import TrainConfig, fit, atomic_json
from .hetero_models import MODELS, make_model, MemoryBank
from .hetero_temporal import prepare, check_prefix
from .hetero_evaluation import predict, summarize, by_step

SEEDS = (42, 123, 2026)
BASE = TrainConfig()
TUNING = {'R0': BASE, 'R1': replace(BASE, dropout=.4),
          'R2': replace(BASE, weight_decay=.001),
          'R3': replace(BASE, learning_rate=.0005)}


def read_json(path):
    return json.loads(Path(path).read_text())


def load_checkpoint(path):
    return torch.load(Path(path)/'best.pt', map_location='cpu', weights_only=True)


def verify_run(path, p, name, cfg, ablation=False):
    path = Path(path)
    m = read_json(path/'metrics.json')
    ck = load_checkpoint(path)
    meta = ck['meta']
    assert meta['model'] == name and meta['config'] == asdict(cfg)
    assert meta['features'] == list(p.feature_names) and meta['audit'] == p.audit
    assert meta['train_end'] == p.train_end and meta['valid_end'] == max(p.snapshots)
    assert bool(meta.get('memory_ablation', False)) == ablation
    assert m['status'] == 'completed' and m['best_epoch'] == ck['best_epoch']
    assert m['threshold'] == ck['threshold']
    h = pd.read_csv(path/'history.csv')
    assert len(h) == m['epochs_completed'] and len(h) <= cfg.epochs
    assert len(h) == cfg.epochs or len(h)-m['best_epoch'] >= cfg.patience
    pred = pd.read_csv(path/'validation_predictions.csv', dtype={'txId':str})
    expected = pd.concat([pd.DataFrame({'txId':p.tx_ids[s.tx_global.numpy()],
                                       'step':step,'y':s.y.numpy()})
                          for step,s in p.snapshots.items() if step>p.train_end], ignore_index=True)
    for col in ('txId','step','y'):
        assert np.array_equal(pred[col].to_numpy(),expected[col].to_numpy()), col
    assert np.isfinite(pred[['score','logit']]).all().all()
    # Round-tripping CSV scores can alter ties at machine precision; allow tiny AP error.
    assert abs(summarize(pred, ck['threshold'])['pr_auc']-m['pr_auc']) < 1e-6
    return m


def run(path, p, name, cfg, device, ablation=False):
    path = Path(path)
    if (path/'metrics.json').exists():
        return verify_run(path,p,name,cfg,ablation)
    gc.collect()
    if torch.device(device).type == 'cuda': torch.cuda.empty_cache()
    fit(name,p,path,cfg,device,resume=(path/'last.pt').exists(),memory_ablation=ablation)
    return verify_run(path,p,name,cfg,ablation)


def baseline(root, name):
    return Path(root)/'outputs/phase06/training/fold_C/seed_42/full'/name


def tune(root, p, out, device):
    out = Path(out); out.mkdir(parents=True,exist_ok=True)
    assert p.train_end == 34 and max(p.snapshots) == 41 and len(p.feature_names)==182
    rows=[]
    for tag,cfg in TUNING.items():
        path = baseline(root,'RATH-Temporal') if tag=='R0' else out/'C6'/tag
        m = verify_run(path,p,'RATH-Temporal',cfg) if tag=='R0' else run(path,p,'RATH-Temporal',cfg,device)
        rows.append({'variant':tag,**asdict(cfg),**m,'run_path':str(path)})
    table=pd.DataFrame(rows).sort_values(['pr_auc','variant'],ascending=[False,True])
    table.to_csv(out/'C6_tuning.csv',index=False)
    tag=table.iloc[0]['variant']
    choice={'variant':tag,'config':asdict(TUNING[tag]),'run_path':str(table.iloc[0]['run_path']),
            'criterion':'validation PR-AUC; ties prefer R0 then R1/R2/R3'}
    path=out/'C6_choice.json'
    if path.exists() and read_json(path)!=choice: raise ValueError('Existing tuning choice differs')
    atomic_json(choice,path)
    return table,choice


def ablate(p,out,choice,device):
    cfg=TrainConfig(**choice['config']); out=Path(out)
    path=out/'C7'/'no_memory'
    m=run(path,p,'RATH-Temporal',cfg,device,ablation=True)
    original=verify_run(choice['run_path'],p,'RATH-Temporal',cfg)
    table=pd.DataFrame([{'variant':'with_memory',**original}, {'variant':'no_memory',**m}])
    table.to_csv(out/'C7_ablation.csv',index=False)
    return table


def repeat(root,p,out,choice,device):
    out=Path(out); rows=[]; manifest=[]
    for name in MODELS:
        for seed in SEEDS:
            cfg=replace(TrainConfig(**choice['config']) if name=='RATH-Temporal' else BASE,seed=seed)
            if seed==42:
                path=Path(choice['run_path']) if name=='RATH-Temporal' else baseline(root,name)
                m=verify_run(path,p,name,cfg)
            else:
                path=out/'C8'/f'seed_{seed}'/name
                m=run(path,p,name,cfg,device)
            rows.append(m)
            manifest.append({'name':name,'seed':seed,'config':asdict(cfg),'run_path':str(path),'ablation':False})
    table=pd.DataFrame(rows)
    table.to_csv(out/'C8_validation_runs.csv',index=False)
    aggregate(table).to_csv(out/'C8_validation_summary.csv',index=False)
    path=out/'C7'/'no_memory'; cfg=TrainConfig(**choice['config'])
    verify_run(path,p,'RATH-Temporal',cfg,True)
    manifest.append({'name':'RATH-Temporal','seed':42,'config':asdict(cfg),'run_path':str(path),'ablation':True})
    # Lock selected configurations and weights before any test inference.
    for item in manifest:
        item['checkpoint_sha256']=hashlib.sha256((Path(item['run_path'])/'best.pt').read_bytes()).hexdigest()
    lock=out/'C9_locked_runs.json'
    if lock.exists() and read_json(lock)!=manifest: raise ValueError('Final selection changed; use a new output directory')
    atomic_json(manifest,lock)
    return table,manifest


def aggregate(table):
    cols=['pr_auc','roc_auc','precision','recall','f1','precision_at_100_or_less','recall_at_100_or_less']
    keys=['model']+(['period'] if 'period' in table else [])
    g=table.groupby(keys,sort=False)[cols].agg(['mean','std','count'])
    g.columns=['_'.join(c) for c in g.columns]
    return g.reset_index()


def model_from(item,p,device):
    path=Path(item['run_path']); ck=load_checkpoint(path)
    assert hashlib.sha256((path/'best.pt').read_bytes()).hexdigest()==item['checkpoint_sha256']
    cfg=TrainConfig(**item['config'])
    assert ck['meta']['features']==list(p.feature_names)
    assert ck['meta']['config']==asdict(cfg)
    assert bool(ck['meta'].get('memory_ablation',False))==item['ablation']
    model=make_model('RATH-Static' if item['ablation'] else item['name'],len(p.feature_names),
                     d=cfg.hidden_dim,dropout=cfg.dropout,use_history=True if item['ablation'] else None).to(device)
    model.load_state_dict(ck['model_state']); model.eval()
    return model,ck,cfg


def history_flags(p):
    rows=[]
    for step,s in p.snapshots.items():
        n=len(s.x); ret=s.history[:,5]>0
        active=torch.zeros(n,dtype=torch.long); hist=active.clone()
        for a,t in (s.inp,s.out.flip(0)):
            active.index_add_(0,t,torch.ones_like(t)); hist.index_add_(0,t,ret[a].long())
        group=np.where(active.numpy()==0,'no_actor',np.where(hist.numpy()>0,'returning','new_only'))
        rows.append(pd.DataFrame({'txId':p.tx_ids[s.tx_global.numpy()], 'step':step,'actor_history':group}))
    return pd.concat(rows,ignore_index=True)


def metric_row(g, threshold):
    k=g[g.y.isin([0,1])]; y=k.y.to_numpy(); pred=k.score.to_numpy()>=threshold
    tp=int(((y==1)&pred).sum()); fp=int(((y==0)&pred).sum()); fn=int(((y==1)&~pred).sum()); tn=int(((y==0)&~pred).sum())
    row={'all_transactions':len(g),'unknown':int((g.y==-1).sum()),'n':len(k),'positives':tp+fn,
         'tp':tp,'fp':fp,'fn':fn,'tn':tn,'threshold':threshold}
    if k.y.nunique()==2: row.update(summarize(k,threshold))
    else:
        row.update({'pr_auc':np.nan,'roc_auc':np.nan,'precision':tp/(tp+fp) if tp+fp else 0.,
                    'recall':tp/(tp+fn) if tp+fn else np.nan,
                    'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                    'precision_at_100_or_less':np.nan,'recall_at_100_or_less':np.nan})
    return row


def ranking(g):
    rows=[]
    # Rank logits rather than saturated sigmoid scores; stable ties by txId.
    for scope,d in [('all',g),('known',g[g.y.isin([0,1])])]:
        d=d.sort_values(['logit','txId'],ascending=[False,True])
        for k in (100,500,1000):
            top=d.head(k)
            rows.append({'scope':scope,'budget':k,'reviewed':len(top),'illicit':int((top.y==1).sum()),
                         'licit':int((top.y==0).sum()),'unknown':int((top.y==-1).sum())})
    return rows


@torch.no_grad()
def export_embeddings(model,p,device,cfg,threshold,path):
    path=Path(path); path.mkdir(parents=True,exist_ok=True)
    model.eval(); bank=MemoryBank(len(p.addresses),cfg.hidden_dim) if getattr(model,'temporal',False) else None
    rows=[]
    for step,cpu in p.snapshots.items():
        s=cpu.to(device); r=model(s,bank.read(s) if bank else None)
        if bank: bank.commit(s,r)
        arrays={'tx_global':cpu.tx_global.numpy(),'tx_z':r.tx_z.cpu().numpy(), 'logit':r.logits.cpu().numpy(),
                'score':torch.sigmoid(r.logits).cpu().numpy()}
        if r.addr_z is not None: arrays.update(addr_global=cpu.addr_global.numpy(),addr_z=r.addr_z.cpu().numpy())
        assert all(np.isfinite(v).all() for v in arrays.values())
        np.savez_compressed(path/f'step_{step:02d}.npz',**arrays)
        rows.append(pd.DataFrame({'tx_global':arrays['tx_global'],'txId':p.tx_ids[arrays['tx_global']],
                                  'step':step,'score':arrays['score'],'logit':arrays['logit'],
                                  'in_training_period':step<=p.train_end,'label_used_for_fit':(step<=p.train_end)&(cpu.y.numpy()>=0),'predicted':(arrays['score']>=threshold).astype(int)}))
    pd.concat(rows,ignore_index=True).to_csv(path/'all_scores.csv',index=False)


def export_graph(p,path):
    path=Path(path); path.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({'tx_global':np.arange(len(p.tx_ids)),'txId':p.tx_ids}).to_csv(path/'tx_ids.csv',index=False)
    pd.DataFrame({'addr_global':np.arange(len(p.addresses)),'address':p.addresses}).to_csv(path/'address_ids.csv',index=False)
    for step,s in p.snapshots.items():
        np.savez_compressed(path/f'step_{step:02d}.npz',tx_global=s.tx_global.numpy(),addr_global=s.addr_global.numpy(),
                            tt=s.tt.numpy(),inp=s.inp.numpy(),out=s.out.numpy())
    # labels separate from graph and embedding arrays, for evaluation only
    pd.concat([pd.DataFrame({'tx_global':s.tx_global.numpy(),'step':t,'y':s.y.numpy()}) for t,s in p.snapshots.items()]).to_csv(path/'labels_evaluation_only.csv',index=False)
    joblib.dump({'imputer':p.imputer,'scaler':p.scaler,'features':p.feature_names,'train_end':p.train_end},path/'preprocessor.joblib')


def final_evaluate(root,p,out,device):
    out=Path(out); manifest=read_json(out/'C9_locked_runs.json')
    assert len(manifest)==10 and len([r for r in manifest if not r['ablation']])==9
    # Same fit cutoff; ensure full preparation never alters dev snapshots.
    full=prepare(root,train_end=34,end_step=49,feature_mode='all',missing_indicator=False,step_encoding=False)
    check_prefix(full,p)
    assert len(full.tx_ids)==203769 and max(full.snapshots)==49
    test=out/'C9'; test.mkdir(exist_ok=True)
    flags=history_flags(full); flags.to_csv(test/'actor_history_flags.csv',index=False)
    exports=out/'exp07_exports'; export_graph(full,exports/'graph')
    metrics=[]; steps=[]; groups=[]; ranks=[]; exports_meta=[]
    for item in manifest:
        name=item['name']; seed=item['seed']; ab=item['ablation']; label='RATH-no-memory' if ab else name
        print('Final:',label,seed,flush=True)
        model,ck,cfg=model_from(item,full,device); threshold=float(ck['threshold'])
        pred=predict(model,full,42,49,device,cfg.hidden_dim).merge(flags,on=['txId','step'],validate='one_to_one')
        assert len(pred)==36824 and int((pred.y==1).sum())==408
        pred['predicted']=(pred.score>=threshold).astype(int)
        folder=test/f'{label}_seed_{seed}'; folder.mkdir(exist_ok=True)
        pred.to_csv(folder/'test_predictions.csv',index=False)
        base={'model':label,'seed':seed,'ablation':ab,'best_epoch':ck['best_epoch']}
        for period,g in [('42-49',pred),('42',pred[pred.step==42]),('43-49',pred[pred.step>=43])]:
            metrics.append({**base,'period':period,**metric_row(g,threshold)})
            for group,d in g.groupby('actor_history'):
                groups.append({**base,'period':period,'actor_history':group,**metric_row(d,threshold)})
            ranks.extend([{**base,'period':period,**r} for r in ranking(g)])
        for step,g in pred.groupby('step'): steps.append({**base,'step':step,**metric_row(g,threshold)})
        if seed==42 and not ab:
            dest=exports/name; export_embeddings(model,full,device,cfg,threshold,dest)
            shutil.copy2(Path(item['run_path'])/'best.pt',dest/'best.pt')
            exports_meta.append({**item,'threshold':threshold,'export_dir':str(dest)})
        del model; gc.collect()
        if torch.device(device).type=='cuda': torch.cuda.empty_cache()
    table=pd.DataFrame(metrics); table.to_csv(test/'test_runs.csv',index=False)
    aggregate(table[~table.ablation]).to_csv(test/'test_summary.csv',index=False)
    pd.DataFrame(steps).to_csv(test/'test_by_step.csv',index=False)
    pd.DataFrame(groups).to_csv(test/'test_history_groups.csv',index=False)
    pd.DataFrame(ranks).to_csv(test/'test_rank_budgets.csv',index=False)
    atomic_json({'prefix_check':'passed','audit':full.audit,'exports':exports_meta,
                 'note':'Train steps 1-34 in-sample; validation 35-41 used for model selection; test 42-49 fixed historical benchmark. Do not use labels as model inputs. Address vectors are per address-step, not final global profile. Edges use local indices into each snapshot IDs.'},exports/'manifest.json')
    return table


def zip_report(out):
    out=Path(out); path=out/'phase06_C6_C9_final_results.zip'
    manifest=read_json(out/'C9_locked_runs.json')
    assert (out/'C9'/'test_summary.csv').exists() and (out/'exp07_exports'/'manifest.json').exists()
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.glob('C[6789]*.*'):
            if f.is_file(): z.write(f,f.name)
        for tag in TUNING:
            t=pd.read_csv(out/'C6_tuning.csv'); run_path=Path(t.loc[t.variant==tag,'run_path'].iloc[0])
            for f in run_path.iterdir():
                if f.suffix in ('.csv','.json'): z.write(f,f'C6_runs/{tag}/{f.name}')
        for item in manifest:
            run_path=Path(item['run_path']); label='RATH-no-memory' if item['ablation'] else item['name']
            for f in run_path.iterdir():
                if f.suffix in ('.csv','.json'): z.write(f,f'locked_runs/{label}_seed_{item["seed"]}/{f.name}')
        for f in (out/'C9').rglob('*.csv'): z.write(f,str(f.relative_to(out)))
        z.write(out/'exp07_exports'/'manifest.json','exp07_export_manifest.json')
    with zipfile.ZipFile(path) as z: assert z.testzip() is None
    return path
