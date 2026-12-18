# Member A (Yuxuan Ji, yj2924): Freddie Mac loan data and default models

This part covers the Freddie Mac loan data, the default label, the data checks and exploration, the
loan-level model and the hazard model M0, and the M0 / M1 / M2 interface in `05_baseline_models.py` that the
other members plug their features into. The code is in `src/a_data/`, `src/a_model/`, `src/common/` and
`scripts/`. The FRED features, the M1 results and Stress Test 1 are Member B's part (`src/b_macro/`); the Beige
Book features are Member C's part (`src/c_text/`).

## Data (Freddie Mac Single-Family Loan-Level Dataset, July 2026 release)

Downloaded from Freddie Mac Clarity (free registration). Standard dataset: about 49.5 M loans originated
1999-01 to 2026-06, monthly performance through 2026-06. Raw files are not committed (licence and size).

1. **Sample** (50,000 loans per vintage 1999-2025, 25,000 for 2026): 1,375,000 loans, 76,002,480 loan-month
   rows; 1.27 GB zipped, 8.3 GB raw text, 0.50 GB as Parquet.
2. **Full vintages 2006 + 2012 + 2020**: 7,140,622 loans, 473,001,445 loan-month rows; 7.33 GB zipped,
   54.6 GB raw text, 4.3 GB as Parquet. By vintage: 2006 has 1,193,544 loans / 76,565,111 rows (1.11 GB zip,
   9.0 GB text); 2012 has 2,033,338 / 185,759,800 (2.84 GB, 21.2 GB); 2020 has 3,913,740 / 210,676,534
   (3.38 GB, 24.4 GB).

Per-quarter counts: `results/full_stats.csv`.

**File format.** Two pipe-delimited files per vintage or quarter, no header. Origination file = 31 fields per
loan (FICO, LTV, CLTV, DTI, rate, state, purpose, occupancy, ...). Performance file = 35 fields per loan-month
(UPB, delinquency status, loan age, modification, zero-balance code, forbearance status, losses, ...).
Layout: `src/common/freddie_layout.py`. Not-available codes (9999, 999, 99, 9) are converted to NULL.

**Data quality** (`results/profile_sample.json`, `results/profile_full.json`).
1. No duplicate loan IDs and no duplicate loan-month keys in either dataset.
2. Missing rates: DTI 6.9 % (sample) and 10.2 % (full vintages), FICO 0.16 % (sample), LTV almost none.
   Missing FICO, LTV and DTI are filled with a typical value and get a missing flag.
3. Ranges: FICO 300-850, DTI 1-65. LTV goes up to 684 (sample) and 980 (full). Freddie Mac allows LTV values
   of 1-998 for relief refinance (HARP) loans and for loans originated from 2018Q2 on, so these values are kept.
4. The sample also has loans in U.S. territories, which have no match in the 51-state FRED table (about 0.1 %
   of the loans still active in December 2025).

## Default definition (target)

A loan defaults in the first month it is 90+ days delinquent, or reaches REO / third-party sale / short sale /
note sale (zero-balance codes 02, 03, 09, 15). Prepaid loans (code 01) and other exits are censored: they stop
adding at-risk months without an event.

**Relief adjustment (main definition `d90_ex_relief`).** 90+ DPD months while the borrower is in forbearance
(assistance status F) or the delinquency is flagged disaster-related do not count. In the sample, 82 % of the
loan-months that first reached 90 DPD in 2020 (14,630 of 17,755) were in COVID forbearance; counting them would
turn a policy program into "defaults" (monthly default rate 175 per 10,000 in June 2020 vs about 5 in normal
months). The raw definition is kept as a sensitivity check (`--definition d90`, results in `results/*_d90raw/`).

**Panel.** One row per loan per month while the loan can still default, up to and including the default month.
Sample panel: 73,620,825 rows, 55,157 defaults. Full-vintage panel: 461,875,758 rows, 254,722 defaults.

## Pipeline (PySpark; same code locally and on Dataproc)

1. `src/a_data/01_ingest_to_parquet.py`: text (local or `gs://`) to typed Parquet partitioned by vintage;
   `--mode append` adds new quarters.
2. `src/a_data/02_build_panel.py`: default label, per-loan table (`loans/`) and loan × month at-risk panel
   (`panel/`); `--vintages` processes one vintage at a time on small machines.
3. `src/a_data/03_data_profile.py`: rows, sizes, missing rates, ranges, duplicate keys.
4. `src/a_model/04_eda.py`: default rate by FICO / LTV / DTI band, vintage curves, monthly default rate.
5. `src/a_model/05_baseline_models.py`: loan-level logistic and discrete-time hazard models, out-of-time test,
   AUC / KS by vintage, calibration, coefficient tables. `--extra-features` and `--feature-sets M0,M1,M2` add
   the FRED and Beige Book features.
6. `src/a_model/06_slide_figures.py`: presentation figures from the CSV outputs.

```
pip install -r requirements.txt
bash scripts/run_local.sh sample          # local Spark (expects ../data/raw_txt/sample/*.txt)
bash scripts/ingest_full_quarter.sh ...   # full vintages, one quarter at a time (keeps disk use low)
CLUSTER=... REGION=... BUCKET=... bash scripts/submit_dataproc.sh sample   # Dataproc
```

## Models

* **Hazard model.** Logistic regression on the loan × month panel: monthly default probability from loan
  traits, loan-age groups (0-6 months is the base group) and, for M1/M2, the state's FRED values and the
  district's Beige Book scores. Spark ML pipeline (StringIndexer, OneHotEncoder, VectorAssembler,
  LogisticRegression), L2 penalty 1e-4.
* **Rare events.** All default months are kept, non-default months are sampled at 5 % and get weight 20.
* **Out-of-time split.** Train on reporting months before 2016-01, test on every loan-month from 2016-01 to
  2026-06 (37,453,704 rows, 16,060 defaults).
* **Feature sets.** M0 = loan traits + loan age; M1 = M0 + `macro_*` (state unemployment, state HPI change,
  mortgage rate); M2 = M1 + `bb_*` (Beige Book housing, labor and credit scores and their changes). The extra
  table is keyed by `state` (2-letter) and `period` (first day of the month).

## Results (sample data)

**Borrower traits** (24-month default rate, loans observed ≥ 24 months, `results/eda_sample/`).
FICO < 620: 9.02 % vs 780+: 0.26 %. LTV > 95: 3.82 % vs ≤ 60: 0.63 %. DTI > 50: 4.50 % vs ≤ 20: 0.56 %.
For the 2005-08 vintages the gaps are about 2-4 times wider in percentage points than for the other vintages
(e.g. LTV > 95: 12.4 % vs ≤ 60: 1.5 %), so trait effects depend on the economy.

**Vintages.** Cumulative default after 60 months (sample): 2006 10.9 %, 2007 13.8 %, 2012 1.4 %, 2020 1.0 %.
The full 2006 / 2012 / 2020 vintages give the same picture on every loan: 10.8 %, 1.34 % and 0.90 % after
60 months; 14.2 % of all 1.19 M loans originated in 2006 eventually defaulted (`results/eda_full/`,
`results/slide_figures/vintage_curves_slide.png`).

**Loan-level logistic regression** (default within 24 months, `results/models_sample/`). Trained on vintages
1999-2014 (800,000 loans), tested on vintages 2015-2025 (481,880 loans, default rate 0.92 %): test AUC 0.790,
KS 0.443; the model predicts 1.77 times the defaults that occurred.

**Hazard model M0** (`results/models_sample/`): test AUC 0.752, KS 0.378, predicted / actual defaults 2.31.
Origination traits rank borrowers well, but without economic data the model cannot follow the level of risk:
trained on a period that includes 2007-2011, it predicts about 2.3 times the defaults seen after 2016, and its
AUC on 1999-2008 loans is only 0.55-0.67.

**Raw 90-day label** (`results/models_sample_d90raw/`): 28,433 test defaults instead of 16,060, test AUC 0.724,
KS 0.332, predicted / actual 1.27.

The final M0 / M1 / M2 run with the bootstrap intervals is in `results/models_final/`.

## Output files

```
results/eda_sample/, results/eda_full/          EDA tables and charts (sample, full vintages)
results/eda_sample_d90raw/                      EDA with the raw 90-day label
results/models_sample/                          loan-level and hazard M0 results
results/models_sample_d90raw/                   models with the raw 90-day label
results/profile_sample.json, profile_full.json  data checks
results/full_stats.csv                          per-quarter sizes of the full vintages
<model>/design_hazard/     hazard design table of the sample (73,620,825 loan-months: loan traits,
                           loan-age groups, event), written by 05_baseline_models.py and used as input
                           for the M1 run and Stress Test 1; not committed because it is built from the
                           licensed Freddie Mac data (rerun 05_baseline_models.py to rebuild it)
results/slide_figures/     figures for the presentation
```

Notes on `results/models_sample/`
1. `coefficients_hazard_M0.csv` was refit with the corrected coefficient table code (same design table, same
   train split, seed 7, 5 % negative sampling with weight 20; 1,845,112 training rows and 39,097 events), so the
   state / purpose / occupancy / channel dummies carry the right labels.
2. The `loan_level` block of `metrics.json` was written from the console output of the same run (the job was
   restarted with `--skip-loan-level` for the hazard part); the numbers are that run's output.
