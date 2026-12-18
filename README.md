# Loans, Macro and Text: Mortgage Default Risk with LLM-Scored Beige Book Signals

EECS E6893 Big Data Analytics, Fall 2026, final project (Columbia University).

**Question.** How do borrower traits and economic conditions drive mortgage default, and do text signals from
the Federal Reserve's Beige Book improve default prediction beyond standard FRED data?

**Team**
1. Yuxuan Ji (yj2924): Freddie Mac loan data, default label, data checks, default models. See
   [`src/a_data/README_MEMBER_A.md`](src/a_data/README_MEMBER_A.md).
2. Wanqing Zhao (wz2760): FRED economic data, state-to-district map, M1 results, Stress Test 1. See
   [`src/b_macro/README_MEMBER_B.md`](src/b_macro/README_MEMBER_B.md).
3. Alisa (Jiayi) He: Beige Book download and LLM scoring, checks of the scores, dashboard, Stress Test 2.
   See [`src/c_text/README.md`](src/c_text/README.md).

**Dashboard:** https://mortgage-beige-book.streamlit.app

## Data

1. **Freddie Mac Single-Family Loan-Level Dataset** (July 2026 release, about 49.5 M loans, 1999-2026).
   We use the official sample (1,375,000 loans, 76.0 M loan-months) for all models, and the full 2006, 2012 and
   2020 vintages (7.14 M loans, 473 M loan-months, 54.6 GB text) to show that the pipeline scales and to check
   default patterns. Raw files are not committed (licence and size).
2. **FRED.** State unemployment rate, state house price index (year-over-year change) and the 30-year mortgage
   rate for 50 states + DC, 1999-2026 (51 × 330 = 16,830 state-months). Each series is shifted by an assumed
   publication delay (mortgage rate 1 month, unemployment 2 months, quarterly house prices 5 months after the
   quarter starts), so a loan-month only uses data that were already out.
3. **Beige Book.** All 232 issues from January 1998 to November 2026 (12 district reports each, 2,784 reports,
   3.2 M words), scored by Gemini on Vertex AI for housing, labor and credit conditions (-2 to +2), with a quote
   from the report for every score.

## Method

1. **Panel.** One row per loan per month while the loan can still default. A loan defaults in the first month
   it is 90+ days late or ends through a credit event; months that are late only because of forbearance or a
   declared disaster are not counted (main label).
2. **Hazard model.** Logistic regression on the loan × month panel in Spark ML. All default months are kept and
   5 % of the other months, with weight 20.
3. **Three nested models.** M0 = loan traits + loan age; M1 = M0 + 3 FRED features; M2 = M1 + 6 Beige Book
   features (housing, labor and credit scores and their changes).
4. **Out-of-time test.** Train on months before 2016-01, test on every loan-month from 2016-01 to 2026-06
   (37,453,704 rows, 16,060 defaults). 95 % intervals from a 6-month block bootstrap over test months
   (2,000 draws), with placebo tests for the Beige Book features.
5. **Stress tests.** Stress Test 1 applies an immediate shock to the M1 model. Stress Test 2 uses a monthly
   model with default and prepayment as competing exits over 36 months.

## Main results (final run, `results/models_final/`)

1. **Ranking.** Test AUC 0.752 (M0), 0.752 (M1) and 0.751 (M2); KS 0.377, 0.381 and 0.379.
2. **Level of defaults.** Predicted / actual defaults falls from 2.32 (M0) to 1.17 (M1), a change of -1.15
   (95 % interval -1.32 to -0.94). M1 vs M0 AUC change: +0.0010 (-0.0116 to +0.0109).
3. **Beige Book.** M2 vs M1 AUC change: -0.0016 (-0.0036 to +0.0001). The only gain is during the 2022-23 rate
   hikes (+0.0010, interval +0.0005 to +0.0021). The scores are stable and follow the economy, but they add no
   stable gain beyond FRED.
4. **Stress Test 1.** For 341,980 loans active in December 2025, the adverse shock raises the mean monthly
   default probability from 0.055 % to 0.152 % (2.79 times).
5. **Stress Test 2.** Cumulative default over 36 months: 1.75 % (baseline), 3.55 % (adverse) and 6.39 %
   (severely adverse).

## How to run

```
pip install -r requirements.txt

# Member A: Freddie Mac data and default models (details in src/a_data/README_MEMBER_A.md)
bash scripts/run_local.sh sample
CLUSTER=... REGION=... BUCKET=... bash scripts/submit_dataproc.sh sample

# Member B: FRED features and state-to-district map (details in src/b_macro/README_MEMBER_B.md)
python src/b_macro/build_macro.py
python src/b_macro/district_mapping.py
python src/b_macro/stress_test_1.py --design <model/sample>/design_hazard --macro results/member_b/macro_features.parquet

# M0 / M1 with the FRED features
python src/a_model/05_baseline_models.py --parquet <parquet/sample> --model <model/sample> \
    --tag sample_M1 --extra-features results/member_b/macro_features.parquet \
    --feature-sets M0,M1 --skip-loan-level

# Member C: Beige Book scores, M2, placebo tests, Stress Test 2, dashboard (all arguments in src/c_text/README.md)
python src/c_text/01_scrape_beige_book.py
python src/c_text/02_score_llm.py batch-submit
python src/c_text/02_score_llm.py batch-collect
python src/c_text/02_score_llm.py assemble
python src/c_text/03_build_bb_features.py --scores data/beige_book/scores_main.parquet \
    --state-map src/c_text/state_to_district.csv --out data/beige_book/bb_features.parquet
python src/c_text/07_merge_features.py
python src/a_model/05_baseline_models.py --parquet <parquet/sample> --model <model/sample> \
    --tag final --extra-features data/extra_features/extra_features.parquet \
    --feature-sets M0,M1,M2 --skip-loan-level
python src/c_text/05_ablation.py --compare "M1 -> M2=<run>/hazard_month_hist.parquet:M1,<run>/hazard_month_hist.parquet:M2"
python src/a_model/07_stress_test_2.py --parquet <parquet/sample> --model <model/sample>
streamlit run src/dashboard/app.py
```

## Repository layout

```
src/common/        Freddie Mac file layout, Spark helpers, monthly histograms for the bootstrap
src/a_data/        01 ingest, 02 panel + default label, 03 data profile, README_MEMBER_A.md
src/a_model/       04 EDA, 05 default models (M0 / M1 / M2), 06 slide figures, 07 Stress Test 2
src/b_macro/       FRED features, state-to-district map, Stress Test 1, README_MEMBER_B.md
src/c_text/        Beige Book scrape, LLM scoring, features, checks, placebo tests, updates, README.md
src/dashboard/     Streamlit dashboard and its data bundle
scripts/           run_local.sh, ingest_full_quarter.sh, submit_dataproc.sh, colab_run.sh
results/
    eda_sample/, eda_full/, eda_sample_d90raw/   data exploration
    profile_sample.json, profile_full.json        data checks
    member_b/              FRED features and state-to-district map
    models_sample/         loan-level and hazard M0 results
    models_sample_d90raw/  models with the raw 90-day label
    models_sample_M1/      earlier M0 vs M1 run (Member B)
    models_final/          final M0 / M1 / M2 run, used in the report
    beige_book/            Beige Book scores, checks and placebo tests
    stress_test_1/         Stress Test 1 outputs
    stress_test_2/         Stress Test 2 outputs
    slide_figures/         figures for the presentation
```
