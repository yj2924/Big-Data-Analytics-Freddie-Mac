"""Join C's monthly state-level scores to macro table after validating keys."""
import argparse,pandas as pd
p=argparse.ArgumentParser(); p.add_argument('--macro',required=True); p.add_argument('--text',required=True); p.add_argument('--out',required=True); a=p.parse_args()
x=pd.read_parquet(a.macro); y=pd.read_parquet(a.text)
for z in [x,y]:
    z['period']=pd.to_datetime(z.period).dt.date; assert not z.duplicated(['state','period']).any()
cols=[c for c in y if c.startswith('bb_')]; assert cols
z=x.merge(y[['state','period']+cols],on=['state','period'],how='left',validate='one_to_one'); print(z[cols].isna().sum()); z.to_parquet(a.out,index=False)
