from pathlib import Path
import pandas as pd
from fingraph.hetero_data import audit

def test_audit(tmp_path):
    raw=tmp_path/'data/raw'; raw.mkdir(parents=True); a=raw/'actors'; a.mkdir()
    tables={raw/'txs_features.csv':{'txId':[1,2],'Time step':[1,2],'f':[0,1]},raw/'txs_classes.csv':{'txId':[1,2],'class':[1,2]},raw/'txs_edgelist.csv':{'txId1':[1],'txId2':[2]},a/'wallets_features.csv':{'address':['a','a','b'],'Time step':[1,2,2],'f':[1,2,3]},a/'wallets_classes.csv':{'address':['a','b'],'class':[1,3]},a/'AddrAddr_edgelist.csv':{'address1':['a'],'address2':['b']},a/'AddrTx_edgelist.csv':{'address':['a','b','missing'],'txId':[1,1,2]},a/'TxAddr_edgelist.csv':{'txId':[2],'address':['b']}}
    for p,d in tables.items(): pd.DataFrame(d).to_csv(p,index=False)
    r=audit(tmp_path,tmp_path/'out',chunksize=1)
    assert r['keys']['wallets_features.csv']['ids_with_multiple_times']==1
    assert r['relations']['AddrTx_edgelist.csv']['unknown_source_id']==1
    assert r['relations']['AddrTx_edgelist.csv']['time_checks']['address_at_tx_time_found']==1
    assert r['relations']['txs_edgelist.csv']['time_checks']['tx_cross_time']==1
    assert (tmp_path/'out/phase06_audit_results.zip').is_file()
