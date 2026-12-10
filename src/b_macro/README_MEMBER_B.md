# Member B — runbook
Copy src/b_macro into the existing repository root, do not replace Member A's code.

## 1. From repository root
```
python -m pip install pandas requests pyarrow matplotlib numpy
python src/b_macro/build_macro.py
python src/b_macro/district_mapping.py
```
Use python3 if necessary. Output: results/member_b/macro_features.parquet (Spark-compatible date), CSV, summary and raw FRED cache. 51 jurisdictions × 330 months = 16,830 expected keys (not verified live). No API key needed for FRED graph CSV. If source IDs or connectivity fail, inspect errors; do not use fabricated rows. The features are unemployment %, HPI year-over-year %, and mortgage rate %. Latest vintage FRED data with approximate publication lags is not strict point-in-time ALFRED data. The district mapping is a coarse proposed assignment, not official exact district boundaries; coordinate with C and preferably use county/ZIP or weighted mapping for split states. 

## 2. Send macro_features.parquet and macro_summary.json to A. A can run:
```
python src/a_model/05_baseline_models.py --parquet PATH_TO_INGESTED_ROOT --model PATH_TO_MODEL_ROOT --extra-features results/member_b/macro_features.parquet --feature-sets M0,M1 --skip-loan-level --tag macro
```
A's existing model script creates design_hazard under model root. It does not need to export a fitted model for our separate stress refit. The stress refit uses the same A feature engineering, split, negative sampling and weights, but drops unmatched macro rows, so compare coverage and do not assume exact coefficient equality. For matched M0/M1/M2 comparisons A should restrict all models to common coverage.

## 3. Once design_hazard exists, run from repo root in A's Spark environment:
```
python src/b_macro/stress_test.py --design PATH_TO_MODEL_ROOT/design_hazard --macro results/member_b/macro_features.parquet --month 2025-12-01
```
Shock is illustrative: +3 pp unemployment, -15% HPI level (relative to unchanged prior-year HPI), +2 pp mortgage rate. Not a forecast. Score identical portfolio in both scenarios. Outputs state-level CSV, portfolio CSV and chart. If month not present choose an available test month. Check signs and report actual results, including counterintuitive changes. Send to C.

## 4. Cloud (requires team credentials)
```
gcloud storage cp results/member_b/macro_features.parquet gs://YOUR_BUCKET/member_b/macro_features.parquet
```
Ask A to run the stress script with the GCS design/macro paths in their Dataproc environment; the repository's existing Spark dependencies and src tree must be present on driver. Copy output CSV/PNG from driver to GCS. Capture job ID and log screenshots. For incremental FRED refresh run build_macro.py --refresh with extended --end; this rewrites the small dimension table, not an implemented Airflow scheduler. Freddie Mac quarterly ingestion is handled by A. Do not claim automatic scheduling or actual deployment until verified.

## 5. C integration
C must supply state/month-aligned Parquet with bb_* features based on release dates. Run merge_text.py with --macro, --text, --out to create combined feature file for A. District mapping is optional and approximate; agree with C before use.

## Slides (draft, update after actual runs)
4: 3 macro features, state/month join, assumed reporting lags, verified row count from summary.
6: FRED -> local Python -> GCS (if uploaded) -> A's Spark hazard design join -> M1 -> scenario outputs -> dashboard. Mark unexecuted stages planned.
8: Baseline vs adverse shock table, actual portfolio/state PD chart from script. No fabricated values.
