# Hazard models M0 vs M1 (sample data, rerun 2026-12-08)

Command (Spark 3.5.3 local[2], Java 17, 2 vCPU / 7 GB RAM cloud VM):

    python src/a_model/05_baseline_models.py --parquet <parquet/sample> --model <model/sample> \
        --tag sample_M1 --extra-features results/member_b/macro_features.parquet \
        --feature-sets M0,M1 --skip-loan-level

Inputs
1. Freddie Mac sample files 1999-2026: 1,375,000 loans, 76,002,480 loan-months.
2. Panel from 02_build_panel.py: 73,620,825 at-risk loan-months, 55,157 defaults.
3. Member B macro table: 51 states, 1999-01 to 2026-06.

Split
1. Train: reporting months before 2016-01 (all 39,097 default months + 5% of the others, weight 20).
2. Test: every loan-month 2016-01 to 2026-06 (37,453,704 rows, 16,060 defaults).

Results
1. M0 (loan traits + loan age): test AUC 0.752, KS 0.377, predicted / actual defaults 2.32.
2. M1 (M0 + unemployment, HPI yoy, mortgage rate): test AUC 0.753, KS 0.381, predicted / actual 1.16.
3. M1 macro odds ratios per +1 pp: unemployment 1.148, HPI yoy 0.960, 30-year mortgage rate 0.982.
4. Largest remaining miss: 2020 (predicted / actual 2.79), when unemployment jumped but defaults
   were suspended by COVID forbearance.
Note: Final numbers are in results/models_final/.
Please use the final results for the report and presentation.
