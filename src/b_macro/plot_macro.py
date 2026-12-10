from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path('results/member_b/macro_features.csv')
out=Path(sys.argv[2]) if len(sys.argv)>2 else p.parent/'figures';out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(p,parse_dates=['period']); assert not d.duplicated(['state','period']).any()
cols=['macro_unemp','macro_hpi_yoy','macro_mortgage_rate']; assert not d[cols].isna().any().any()
m=d.groupby('period')[cols].mean(); assert d.groupby('period').macro_mortgage_rate.nunique().eq(1).all()
plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white'})
for c,title,yl,fn in zip(cols,['State-average unemployment rate','State-average house price growth','U.S. 30-year mortgage rate'],['Unemployment rate (%)','HPI year-over-year growth (%)','Mortgage rate (%)'],['01_unemployment','02_hpi_growth','03_mortgage_rate']):
 fig,ax=plt.subplots(figsize=(10,4.4)); ax.plot(m.index,m[c],lw=2.2); ax.axhline(0,lw=.6,alpha=.4) if c=='macro_hpi_yoy' else None; ax.set_title(title,loc='left',fontweight='bold'); ax.set_ylabel(yl);ax.grid(axis='y',alpha=.2);fig.text(.1,.02,'Source: FRED processed features | Jan 1999–Jun 2026 | '+('Unweighted mean of 50 states + DC' if c!='macro_mortgage_rate' else 'National series, not state-specific'),fontsize=9);fig.tight_layout(rect=[0,.06,1,1]);fig.savefig(out/(fn+'.png'),dpi=220);plt.close(fig)
fig,ax=plt.subplots(figsize=(10,4.8));
for c,label in zip(cols,['Unemployment rate (state mean)','HPI YoY growth (state mean)','30-year mortgage rate (U.S.)']): ax.plot(m.index,m[c],lw=2,label=label)
ax.axhline(0,lw=.7,alpha=.5);ax.set_title('Macroeconomic conditions over time',loc='left',fontweight='bold');ax.set_ylabel('Percent (%)');ax.legend(loc='upper left',frameon=False,fontsize=9);ax.grid(axis='y',alpha=.2);fig.text(.1,.02,'Source: FRED processed features | Unweighted mean across 50 states + DC where applicable',fontsize=9);fig.tight_layout(rect=[0,.06,1,1]);fig.savefig(out/'04_macro_overview.png',dpi=220);plt.close(fig)
m.to_csv(out/'monthly_summary.csv'); print(d.shape, m.idxmax(),m.max(),m.idxmin(),m.min())
