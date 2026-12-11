"""Check every case of cases_v2.json against the three rules, using the K=3 unseen-building TFT interval and the raw data.
Units: kWh per ping. Usage: python llm/check_cases.py   (from the repository root)"""
import json, glob, numpy as np, pandas as pd
P=3.305785
C=json.load(open('llm/cases_v2.json',encoding='utf-8'))
te=pd.concat([pd.read_parquet(f) for f in glob.glob('runs/kfold/predictions/tft_quantile_encoder_fold*.parquet')]); te=te[te.scope=='unseen']; te['t']=te.target_timestamp.astype(str).str[:16]
te=te.set_index(['building_id','t'])
d=pd.read_parquet('data/office279'); d['li']=d.load_intensity*P; d['off']=(d.is_weekend==1)|(d.hour<9)|(d.hour>=17)
tr=d[d.timestamp<'2017-06-01']
def bl(g):
    v=g.li[g.off]; a,b=v.quantile([.25,.75]); return v.median()+1.5*(b-a)
base={b:bl(g) for b,g in tr[tr.building_id.isin([c['building_id'] for c in C])].groupby('building_id')}
eui=tr.groupby('building_id').agg(EUI=('li','sum'),sqm=('sqm','first'),s=('site_id','first')); eui['g']=eui.s+'_'+pd.qcut(eui.sqm,4,labels=False).astype(str); n=eui.g.map(eui.g.value_counts())
eui['pct']=np.where(n<4,eui.groupby('s').EUI.rank(pct=True),eui.groupby('g').EUI.rank(pct=True))
for c in C:
    e=eui.loc[c['building_id']]
    if c['type']=='peer': print(c['case_id'],c['building_id'],'EUI',round(e.EUI,1),'vs',c['EUI'],'| pct',round(e.pct,3),'vs',c['percentile']); continue
    r=te.loc[(c['building_id'],c['timestamp'])]; off=bool(d.off[(d.building_id==c['building_id'])&(d.timestamp==c['timestamp'])].iloc[0])
    out='HIGH' if r.y>r['q0.9']+1e-6 else 'LOW' if r.y<r['q0.1']-1e-6 else 'in'
    print(c['case_id'],c['type'],c['timestamp'],'y %.4f case %.4f (x%.2f) interval %.4f-%.4f R1=%s | base %.4f R2=%s | pct %.2f R3=%s'%(r.y,c['load_intensity'],c['load_intensity']/r.y,r['q0.1'],r['q0.9'],out,base[c['building_id']],off and r.y>base[c['building_id']],e.pct,e.pct>=.75))
