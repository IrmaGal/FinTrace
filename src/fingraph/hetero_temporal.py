"""Phase 06: observed-step snapshots; no original wallet features or labels."""
from dataclasses import dataclass, fields, replace
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
from .hetero_data import locate

NAMED = ['total_BTC','fees','size','num_input_addresses','num_output_addresses',
         *[f'{side}_BTC_{stat}' for side in ('in','out')
           for stat in ('min','max','mean','median','total')]]
FOLDS = {'A': (20,27), 'B': (27,34), 'C': (34,41)}
FINAL_SPLIT = (34,41,49)

@dataclass
class Snapshot:
    step: int
    tx_global: torch.Tensor
    addr_global: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor
    a: torch.Tensor       # current observed counts, log1p
    history: torch.Tensor # strictly earlier observed steps
    tt: torch.Tensor      # directed original tx->tx
    inp: torch.Tensor     # address -> tx
    out: torch.Tensor     # tx -> address

    def to(self, device):
        return replace(self, **{f.name: getattr(self,f.name).to(device)
                               for f in fields(self) if f.name != 'step'})

@dataclass
class Prepared:
    snapshots: dict
    tx_ids: np.ndarray
    addresses: np.ndarray
    feature_names: list
    train_end: int
    feature_mode: str
    imputer: object
    scaler: object
    audit: dict


def prepare(root, train_end=34, end_step=41, feature_mode='all',
            missing_indicator=False, step_encoding=False):
    """Fit on steps <= train_end; build only steps <= end_step.
    named15: transparent tx attributes, provisional as-of-step availability.
    local_named: additionally anonymous local features (availability unverified).
    all: published 182 transaction features; availability conditional on dataset provenance.
    """
    if not 1 <= train_end <= end_step <= 49:
        raise ValueError('Invalid chronological cutoffs')
    paths = locate(root)
    def read(name, cols=None):
        d = pd.read_csv(paths[name], usecols=cols, dtype='string')
        return d.apply(lambda c: c.str.strip())
    header = pd.read_csv(paths['txs_features.csv'], nrows=0).columns.tolist()
    if feature_mode == 'named15': names = NAMED.copy()
    elif feature_mode == 'local_named':
        names = [c for c in header if c.startswith('Local_feature_')] + NAMED
    elif feature_mode == 'all':
        names = [c for c in header if c not in {'txId','Time step','class','label','raw_label'}]
        if len(names) != 182: raise ValueError(f'Expected 182 transaction features, got {len(names)}')
    else: raise ValueError(feature_mode)
    df = pd.read_csv(paths['txs_features.csv'], usecols=['txId','Time step',*names], dtype={'txId':'string'})
    df['txId'] = df['txId'].str.strip()
    df['_csv_order'] = np.arange(len(df))
    df['Time step'] = pd.to_numeric(df['Time step'], errors='raise').astype(int)
    assert df.txId.notna().all() and df.txId.is_unique
    assert df['Time step'].between(1,49).all()
    all_ids = set(df.txId)
    all_steps = df.set_index("txId")["Time step"]
    df = df[df['Time step'] <= end_step].sort_values(['Time step','txId']).reset_index(drop=True)
    ids = df.txId.to_numpy(dtype=str)
    steps = df['Time step'].to_numpy(dtype=np.int64)
    idx = pd.Series(np.arange(len(df)), index=df.txId)
    classes = read('txs_classes.csv', ['txId','class'])
    assert classes.txId.is_unique
    y = df.txId.map(classes.set_index('txId')['class']).map({'1':1,'2':0,'3':-1})
    assert y.notna().all()
    x = df[names].apply(pd.to_numeric, errors='raise').to_numpy(dtype=np.float32, na_value=np.nan)
    x[~np.isfinite(x)] = np.nan
    train = steps <= train_end
    if np.any(np.isnan(x[train]).all(axis=0)):
        raise ValueError('A selected feature is entirely missing in training')
    missing = np.isnan(x).any(axis=1)
    # Phase05 fits in original CSV row order, with float32 raw features.
    fit_order = np.argsort(df['_csv_order'].to_numpy()[train])
    fit_x = x[train][fit_order]
    imputer = SimpleImputer(strategy='median', keep_empty_features=True)
    imputer.fit(fit_x)
    scaler = QuantileTransformer(n_quantiles=min(1000,int(train.sum())),
                                 output_distribution='normal', random_state=42)
    scaler.fit(imputer.transform(fit_x).astype(np.float64))
    x = scaler.transform(imputer.transform(x).astype(np.float64)).astype(np.float32)
    if missing_indicator:
        x = np.column_stack([x, missing.astype(np.float32)])
        names = names + ['missing_selected_features']
    if step_encoding:
        x = np.column_stack([x, (steps/49).astype(np.float32)])
        names = names + ['step_index_scaled']
    # Build observed incidences only. Stable IDs sorted by first observed step, then address.
    def incidence(file, column):
        d = read(file, ['txId',column]).rename(columns={column:'address'})
        assert d.txId.isin(all_ids).all() and d.address.notna().all()
        d['t'] = d.txId.map(idx)
        d = d[d.t.notna()].copy()
        assert d.address.notna().all()
        d['t'] = d.t.astype(np.int64)
        d['step'] = steps[d.t.to_numpy()]
        return d[['address','t','step']].drop_duplicates()
    at = incidence('AddrTx_edgelist.csv','input_address')
    ta = incidence('TxAddr_edgelist.csv','output_address')
    first = pd.concat([at,ta]).groupby('address',as_index=False).step.min().sort_values(['step','address'])
    addresses = first.address.to_numpy(dtype=str)
    aid = pd.Series(np.arange(len(first)),index=first.address)
    for d in (at,ta): d['a'] = d.address.map(aid).astype(np.int64)
    tt = read('txs_edgelist.csv',['txId1','txId2'])
    assert tt.txId1.isin(all_ids).all() and tt.txId2.isin(all_ids).all()
    assert (tt.txId1.map(all_steps) == tt.txId2.map(all_steps)).all()
    tt['s'] = tt.txId1.map(idx); tt['d'] = tt.txId2.map(idx)
    # Original audit confirms no cross-step TT; fail rather than silently discard if violated.
    tt = tt.dropna(subset=['s','d']).drop_duplicates(['s','d'])
    tt[['s','d']] = tt[['s','d']].astype(np.int64)
    tt['step'] = steps[tt.s.to_numpy()]
    assert np.array_equal(tt.step.to_numpy(), steps[tt.d.to_numpy()])
    def groups(d): return {int(s):g for s,g in d.groupby('step')}
    ag, bg, tg = groups(at), groups(ta), groups(tt)
    n = len(addresses)
    prev_steps = np.zeros(n,np.int64); prev_tx = prev_steps.copy()
    prev_in = prev_steps.copy(); prev_out = prev_steps.copy(); last = prev_steps.copy()
    snapshots = {}
    def tensor(a): return torch.from_numpy(np.ascontiguousarray(a))
    for s in sorted(np.unique(steps)):
        ti = np.flatnonzero(steps == s)
        a = ag.get(int(s),at.iloc[:0]); b = bg.get(int(s),ta.iloc[:0]); e = tg.get(int(s),tt.iloc[:0])
        ai = np.union1d(a.a.to_numpy(),b.a.to_numpy()).astype(np.int64)
        ia = np.searchsorted(ai,a.a.to_numpy()); it = np.searchsorted(ti,a.t.to_numpy())
        oa = np.searchsorted(ai,b.a.to_numpy()); ot = np.searchsorted(ti,b.t.to_numpy())
        ni = np.bincount(ia,minlength=len(ai)); no = np.bincount(oa,minlength=len(ai))
        pairs = np.unique(np.column_stack([np.r_[ia,oa],np.r_[it,ot]]),axis=0)
        nt = np.bincount(pairs[:,0],minlength=len(ai))
        current = np.log1p(np.column_stack([ni,no,nt,ni+no-nt])).astype(np.float32)
        gap = np.where(last[ai] > 0,s-last[ai],0)
        history = np.column_stack([np.log1p(prev_steps[ai]),np.log1p(prev_tx[ai]),
                                   np.log1p(prev_in[ai]),np.log1p(prev_out[ai]),
                                   np.log1p(gap),prev_steps[ai]>0]).astype(np.float32)
        snapshots[int(s)] = Snapshot(int(s), tensor(ti), tensor(ai), tensor(x[ti]),
             tensor(y.iloc[ti].to_numpy(dtype=np.int64)), tensor(current), tensor(history),
             tensor(np.stack([np.searchsorted(ti,e.s.to_numpy()),np.searchsorted(ti,e.d.to_numpy())])),
             tensor(np.stack([ia,it])),tensor(np.stack([ot,oa])))
        prev_steps[ai] += 1; prev_tx[ai] += nt; prev_in[ai] += ni; prev_out[ai] += no; last[ai] = s
    audit = {'tx':len(ids),'addresses':n,'input_edges':len(at),'output_edges':len(ta),
             'tt_edges':len(tt),'missing_selected':int(missing.sum()),
             'fit_rows':int(train.sum()),'no_actor_tx':int(len(ids)-len(set(at.t)|set(ta.t)))}
    return Prepared(snapshots,ids,addresses,names,train_end,feature_mode,imputer,scaler,audit)


def check_prefix(full, prefix):
    """Compare two independent preparations with the same training cutoff."""
    assert full.train_end == prefix.train_end and full.feature_names == prefix.feature_names
    assert set(prefix.snapshots) <= set(full.snapshots)
    for step,b in prefix.snapshots.items():
        a = full.snapshots[step]
        for f in fields(a):
            if f.name != 'step':
                torch.testing.assert_close(getattr(a,f.name),getattr(b,f.name),rtol=0,atol=0)
        assert np.array_equal(full.tx_ids[a.tx_global.numpy()],prefix.tx_ids[b.tx_global.numpy()])
        assert np.array_equal(full.addresses[a.addr_global.numpy()],prefix.addresses[b.addr_global.numpy()])
