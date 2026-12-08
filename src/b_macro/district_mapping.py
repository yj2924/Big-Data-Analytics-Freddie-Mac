"""Approximate dominant-district mapping, NOT county-level Federal Reserve boundaries."""
import pandas as pd
from pathlib import Path
GROUPS={1:'CT ME MA NH RI VT',2:'NY NJ',3:'DE PA',4:'OH KY',5:'DC MD NC SC VA WV',6:'AL FL GA TN MS LA',7:'IL IN IA MI WI',8:'MO AR',9:'MN MT ND SD',10:'CO KS NE OK WY NM',11:'TX',12:'AK AZ CA HI ID NV OR UT WA'}
if __name__=='__main__':
    x=pd.DataFrame([(s,k) for k,v in GROUPS.items() for s in v.split()],columns=['state','district']); assert len(x)==51 and x.state.is_unique
    out=Path('results/member_b'); out.mkdir(parents=True,exist_ok=True); x.to_csv(out/'state_district_mapping.csv',index=False)
