"""Fit A's exact hazard pipeline on its existing design table, then stress same test-month portfolio."""
import argparse, importlib.util, sys
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pyspark.sql import functions as F
from pyspark.ml.functions import vector_to_array

def main():
    p=argparse.ArgumentParser(); p.add_argument('--design',required=True); p.add_argument('--macro',required=True); p.add_argument('--month',default='2025-12-01'); p.add_argument('--out',default='results/stress_test_1'); p.add_argument('--test-start',default='2016-01-01'); p.add_argument('--neg-rate',type=float,default=.05); a=p.parse_args()
    root=Path(__file__).resolve().parents[2]; spec=importlib.util.spec_from_file_location('a_model',root/'src/a_model/05_baseline_models.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    spark=m.get_spark('member-b-stress'); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    d=spark.read.parquet(a.design).join(spark.read.parquet(a.macro),['state','period'],'left').withColumn('label',F.col('event').cast('double'))
    macro=['macro_unemp','macro_hpi_yoy','macro_mortgage_rate']; nums=['fico_c','fico_missing','ltv_c','ltv_missing','cltv_gap','dti_c','dti_missing','rate_spread','log_upb','has_mi','multi_unit','single_borrower','short_term','arm']; ages=[f'age_{lo}_{hi if hi<10000 else "plus"}' for lo,hi in m.AGE_BUCKETS[1:]]
    if a.month<a.test_start: raise ValueError('Stress month must be out of time')
    # Exclude unknown jurisdictions/missing macro values, report coverage.
    total=d.where(F.col('period')==F.to_date(F.lit(a.month))).count(); d=d.dropna(subset=macro)
    tr=d.where(F.col('period')<F.to_date(F.lit(a.test_start))).where((F.col('event')==1)|(F.rand(seed=7)<a.neg_rate)).withColumn('w',F.when(F.col('event')==1,1.).otherwise(1./a.neg_rate))
    te=d.where(F.col('period')==F.to_date(F.lit(a.month))).cache(); n=te.count(); print('Coverage',n,total); assert n>0
    model=m.build_pipeline(nums+ages+macro,m.CATS,weight='w').fit(tr)
    # -15% current HPI relative to baseline, prior-year HPI unchanged.
    adverse=te.withColumn('macro_unemp',F.least(F.lit(100.),F.col('macro_unemp')+3.)).withColumn('macro_hpi_yoy',100.*(.85*(1.+F.col('macro_hpi_yoy')/100.)-1.)).withColumn('macro_mortgage_rate',F.col('macro_mortgage_rate')+2.)
    results=[]
    for name,df in [('baseline',te),('adverse',adverse)]:
        scores=model.transform(df).withColumn('pd',vector_to_array('probability')[1]); agg=scores.groupBy('state').agg(F.count('*').alias('n'),F.avg('pd').alias('mean_pd')).toPandas(); agg['scenario']=name; results.append(agg)
    x=pd.concat(results); x['expected_defaults']=x.n*x.mean_pd; x['period']=a.month; x.to_csv(out/'stress_test_results.csv',index=False)
    national=x.groupby('scenario').agg(n=('n','sum'),expected_defaults=('expected_defaults','sum')); national['mean_pd']=national.expected_defaults/national.n; national.to_csv(out/'stress_portfolio.csv'); print(national)
    (national.mean_pd*100).reindex(['baseline','adverse']).plot.bar(ylabel='Predicted monthly default (%)',title='Mortgage stress test — '+a.month,rot=0); plt.tight_layout(); plt.savefig(out/'stress_test_chart.png',dpi=180); spark.stop()
if __name__=='__main__': main()
