"""Phase 06: read-only, chunked schema and linkage audit (no model training)."""
from pathlib import Path
import json
import re
import zipfile
import pandas as pd
import numpy as np

FILES = ('txs_features.csv','txs_classes.csv','txs_edgelist.csv','wallets_features.csv','wallets_classes.csv','AddrAddr_edgelist.csv','AddrTx_edgelist.csv','TxAddr_edgelist.csv')

def norm(s): return re.sub(r'[^a-z0-9]', '', str(s).lower())

def locate(root):
    root=Path(root); raw=root/'data'/'raw'
    if not raw.is_dir(): raise FileNotFoundError(f'Ne postoji {raw}; provjeri Copy path u Colabu.')
    candidates=list(raw.rglob('*'))
    result={}
    for name in FILES:
        matches=[p for p in candidates if p.is_file() and p.name.lower()==name.lower()]
        if not matches: raise FileNotFoundError(f'{name} nije pronađen u {raw}. Sadržaj: {[str(p.relative_to(raw)) for p in candidates][:80]}')
        if len(matches)>1: raise ValueError(f'Više kopija {name}: {matches}')
        result[name]=matches[0]
    return result

def pick(cols, aliases):
    hits=[c for c in cols if norm(c) in aliases]
    return hits[0] if len(hits)==1 else None

TIME={'timestep','time','timestamp','timeperiod','step'}
TX={'txid','transactionid','tx','transaction'}
ADDR={'address','wallet','walletid','addressid','addr','bitcoinaddress'}
CLASS={'class','label','rawlabel'}
# Endpoint aliases are only suggestions; ambiguous schemas require explicit overrides.
ENDPOINTS={
 'txs_edgelist.csv':({'txid1','source','src'},{'txid2','target','dst','destination'}),
 'AddrAddr_edgelist.csv':({'address1','addr1','wallet1','source','src','inputaddress'},{'address2','addr2','wallet2','target','dst','destination','outputaddress'}),
 'AddrTx_edgelist.csv':(ADDR|{'address1','addr1','source','src','inputaddress'},TX|{'txid2','target','dst','destination'}),
 'TxAddr_edgelist.csv':(TX|{'txid1','source','src'},ADDR|{'address2','addr2','target','dst','destination','outputaddress'})}

def clean(s): return s.astype('string').str.strip().replace('',pd.NA)

def audit(root, out, overrides=None, chunksize=50000):
    """Write schema, exact key/edge checks, samples and unresolved issues. Overrides: {filename: {id,time,label,src,dst: actual column}}."""
    out=Path(out); out.mkdir(parents=True,exist_ok=True); paths=locate(root); overrides=overrides or {}
    report={'files':{},'keys':{},'relations':{},'issues':[], 'notes':['IDs are strings; no ID coercion or label joins on time without evidence.', 'Time matches describe snapshot membership, not proof of feature availability.', 'No labels or features are modified; no graph is constructed.']}
    profiles=[]; roles={}; keys={}
    for name,p in paths.items():
        with p.open('rb') as f:
            if f.read(100).startswith(b'version https://git-lfs.github.com'): raise ValueError(f'{p}: Git LFS pointer, not CSV')
        cols=pd.read_csv(p,nrows=0).columns.tolist()
        r={'time':pick(cols,TIME)}
        if name in ENDPOINTS:
            a,b=ENDPOINTS[name]; r.update(src=pick(cols,a),dst=pick(cols,b))
        else: r.update(id=pick(cols,TX if name.startswith('txs') else ADDR),label=pick(cols,CLASS))
        r.update(overrides.get(name,{})); roles[name]=r
        for k,v in r.items():
            if v is not None and v not in cols: raise ValueError(f'{name}: {k}={v} not in {cols}')
        counts={c:0 for c in cols}; numeric={c:0 for c in cols}; inf={c:0 for c in cols}; n=0; labels={}; times={}; sample=[]
        for chunk in pd.read_csv(p,chunksize=chunksize,dtype='string'):
            n+=len(chunk)
            if not sample: sample=chunk.head(5).fillna('').to_dict('records')
            for c in cols:
                s=clean(chunk[c]); counts[c]+=int(s.isna().sum())
                x=pd.to_numeric(s,errors='coerce'); numeric[c]+=int(x.notna().sum()); inf[c]+=int(np.isinf(x.to_numpy(dtype=float,na_value=np.nan)).sum())
            for role,d in [('label',labels),('time',times)]:
                if r.get(role):
                    for val,count in clean(chunk[r[role]]).fillna('<missing>').value_counts().items(): d[str(val)]=d.get(str(val),0)+int(count)
        for c in cols: profiles.append({'file':name,'column':c,'rows':n,'missing':counts[c],'numeric_parseable':numeric[c],'infinite':inf[c]})
        report['files'][name]={'path':str(p),'bytes':p.stat().st_size,'rows':n,'columns':cols,'roles':r,'sample':sample,'labels':labels,'times':times}
        print(name,n,'rows',len(cols),'columns',r,flush=True)
        if name not in ENDPOINTS:
            if not r.get('id'):
                report['issues'].append(f'{name}: unresolved ID column'); continue
            use=list(dict.fromkeys(v for v in r.values() if v is not None)); df=pd.read_csv(p,usecols=use,dtype='string').apply(clean); df=df.rename(columns={v:k for k,v in r.items() if v is not None}); keys[name]=df
            info={'missing_id':int(df.id.isna().sum()),'unique_ids':int(df.id.nunique()),'duplicate_id_rows_beyond_first':int(df.id.duplicated().sum())}
            if 'time' in df:
                info.update(missing_time=int(df.time.isna().sum()),duplicate_id_time_rows_beyond_first=int(df.duplicated(['id','time']).sum()),ids_with_multiple_times=int((df.groupby('id').time.nunique()>1).sum()))
            if 'label' in df: info['ids_with_conflicting_labels']=int((df.groupby('id').label.nunique()>1).sum())
            report['keys'][name]=info
    for kind,feature,cls in [('tx','txs_features.csv','txs_classes.csv'),('address','wallets_features.csv','wallets_classes.csv')]:
        if feature in keys and cls in keys:
            a=set(keys[feature].id.dropna()); b=set(keys[cls].id.dropna()); report['keys'][kind+'_coverage']={'features_without_class_id':len(a-b),'classes_without_feature_id':len(b-a),'shared_ids':len(a&b)}
            if 'time' in keys[feature] and 'time' in keys[cls]:
                aa=set(map(tuple,keys[feature][['id','time']].dropna().itertuples(index=False,name=None))); bb=set(map(tuple,keys[cls][['id','time']].dropna().itertuples(index=False,name=None))); report['keys'][kind+'_coverage'].update(feature_pairs_without_class=len(aa-bb),class_pairs_without_feature=len(bb-aa))
    tx=keys.get('txs_features.csv'); addr=keys.get('wallets_features.csv')
    sets={}; pairs={}; tm={}
    for typ,df in [('tx',tx),('address',addr)]:
        if df is None: continue
        sets[typ]=set(df.id.dropna());
        if 'time' in df:
            pairs[typ]=pd.MultiIndex.from_frame(df[['id','time']].dropna().drop_duplicates()); unique=df[['id','time']].dropna().drop_duplicates(); unique=unique[~unique.id.duplicated(keep=False)]; tm[typ]=unique.set_index('id').time
    types={'txs_edgelist.csv':('tx','tx'),'AddrAddr_edgelist.csv':('address','address'),'AddrTx_edgelist.csv':('address','tx'),'TxAddr_edgelist.csv':('tx','address')}
    for name,(st,dt) in types.items():
        r=roles[name]; info={'source_type':st,'target_type':dt,'rows':0,'missing_source_id':0,'missing_target_id':0,'unknown_source_id':0,'unknown_target_id':0,'both_ids_found':0,'same_type_self_loops':0,'time_checks':{},'unmatched_examples':[]}; report['relations'][name]=info
        if not r.get('src') or not r.get('dst') or st not in sets or dt not in sets:
            report['issues'].append(f'{name}: unresolved endpoints or node keys'); info['status']='unresolved'; continue
        use=list(dict.fromkeys(v for v in r.values() if v is not None))
        def inc(k,v): info['time_checks'][k]=info['time_checks'].get(k,0)+int(v)
        for chunk in pd.read_csv(paths[name],usecols=use,dtype='string',chunksize=chunksize):
            s=clean(chunk[r['src']]); d=clean(chunk[r['dst']]); sm=s.isin(sets[st]); dm=d.isin(sets[dt]); info['rows']+=len(chunk); info['missing_source_id']+=int(s.isna().sum()); info['missing_target_id']+=int(d.isna().sum()); info['unknown_source_id']+=int((s.notna()&~sm).sum()); info['unknown_target_id']+=int((d.notna()&~dm).sum()); info['both_ids_found']+=int((sm&dm).sum());
            if st==dt: info['same_type_self_loops']+=int((s==d).sum())
            if len(info['unmatched_examples'])<5: info['unmatched_examples']+=chunk.loc[~(sm&dm)].head(5-len(info['unmatched_examples'])).fillna('').to_dict('records')
            ts=s.map(tm[st]) if st in tm else None; td=d.map(tm[dt]) if dt in tm else None
            if st==dt=='tx' and ts is not None and td is not None:
                ok=ts.notna()&td.notna(); inc('tx_time_comparable',ok.sum()); inc('tx_cross_time',(ok&ts.ne(td)).sum())
            if st!=dt:
                at,tt=(s,td) if st=='address' else (d,ts)
                if tt is not None and 'address' in pairs:
                    ok=at.notna()&tt.notna(); match=pd.MultiIndex.from_arrays([at,tt]).isin(pairs['address']); inc('address_at_tx_time_comparable',ok.sum()); inc('address_at_tx_time_found',(ok&match).sum())
            if r.get('time'):
                et=clean(chunk[r['time']]); inc('edge_time_missing',et.isna().sum())
                for role,typ,ids in [('source',st,s),('target',dt,d)]:
                    if typ in pairs:
                        ok=ids.notna()&et.notna(); match=pd.MultiIndex.from_arrays([ids,et]).isin(pairs[typ]); inc(role+'_edge_time_comparable',ok.sum()); inc(role+'_edge_time_found',(ok&match).sum())
        info['status']='checked'
    pd.DataFrame(profiles).to_csv(out/'column_profile.csv',index=False)
    (out/'audit_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
    lines=['# Phase 06 — Actors audit','', '## Files']
    for n,f in report['files'].items(): lines.append(f"- {n}: {f['rows']:,} rows; roles={f['roles']}")
    lines+=['','## Keys',json.dumps(report['keys'],indent=2,ensure_ascii=False),'','## Relations',json.dumps(report['relations'],indent=2,ensure_ascii=False),'','## Issues',*(report['issues'] or ['No unresolved column roles detected; inspect checks before building graph.'])]
    (out/'audit_summary.txt').write_text('\n'.join(lines),encoding='utf-8')
    with zipfile.ZipFile(out/'phase06_audit_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for n in ['audit_report.json','column_profile.csv','audit_summary.txt']: z.write(out/n,n)
    return report
