"""Download FRED latest-vintage series; conservative reporting lags, not historical vintages."""
import argparse, io, json, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests
STATES='AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY'.split()
FEATURES=['macro_unemp','macro_hpi_yoy','macro_mortgage_rate']
def fetch(series, cache, refresh):
    path=cache/f'{series}.csv'
    if refresh or not path.exists():
        for attempt in range(4):
            try:
                r=requests.get('https://fred.stlouisfed.org/graph/fredgraph.csv',params={'id':series},timeout=60); r.raise_for_status()
                x=pd.read_csv(io.StringIO(r.text)); assert series in x.columns and len(x)>0
                path.write_text(r.text); break
            except Exception:
                if attempt==3: raise
                time.sleep(2**attempt)
    x=pd.read_csv(path); return pd.Series(pd.to_numeric(x[series],errors='coerce').to_numpy(),index=pd.to_datetime(x.iloc[:,0])).dropna().sort_index()
def build(start,end,out,refresh=False):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); cache=out/'raw_fred'; cache.mkdir(exist_ok=True)
    ids=['MORTGAGE30US']+[s+suffix for s in STATES for suffix in ['UR','STHPI']]
    with ThreadPoolExecutor(max_workers=4) as pool:
        data=dict(zip(ids,pool.map(lambda s:fetch(s,cache,refresh),ids)))
    months=pd.date_range(start,end,freq='MS'); rows=[]
    # Previous complete month for weekly rates; two months for unemployment;
    # quarterly HPI available conservatively five months after quarter start.
    rate=data['MORTGAGE30US'].resample('MS').mean(); rate.index+=pd.DateOffset(months=1)
    for s in STATES:
        u=data[s+'UR'].copy(); u.index=u.index.to_period('M').to_timestamp()+pd.DateOffset(months=2)
        h=data[s+'STHPI'].resample('QS').last(); h=h.pct_change(4,fill_method=None)*100; h=h.dropna(); h.index+=pd.DateOffset(months=5)
        frame=pd.DataFrame({'state':s,'period':months,'macro_unemp':u.reindex(months,method='ffill').values,'macro_hpi_yoy':h.reindex(months,method='ffill').values,'macro_mortgage_rate':rate.reindex(months,method='ffill').values}); rows.append(frame)
    df=pd.concat(rows,ignore_index=True); assert not df.duplicated(['state','period']).any()
    if df[FEATURES].isna().any().any(): raise ValueError('Missing features: '+str(df[FEATURES].isna().sum().to_dict()))
    df.to_csv(out/'macro_features.csv',index=False); df['period']=df.period.dt.date; df.to_parquet(out/'macro_features.parquet',index=False)
    summary={'rows':len(df),'states':df.state.nunique(),'start':str(df.period.min()),'end':str(df.period.max()),'missing':df[FEATURES].isna().sum().to_dict(),'vintage_limitation':'Latest revised FRED observations with assumed release lags, not ALFRED point-in-time.'}; (out/'macro_summary.json').write_text(json.dumps(summary,indent=2)); print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--start',default='1999-01-01'); p.add_argument('--end',default='2026-06-01'); p.add_argument('--out',default='results/member_b'); p.add_argument('--refresh',action='store_true'); a=p.parse_args(); build(a.start,a.end,a.out,a.refresh)
