
# Member B: Macroeconomic Data and Stress Testing

## Overview

This module collects and processes macroeconomic data from FRED, prepares geographic mappings, supports the M1 mortgage default model, and evaluates mortgage default risk under different economic scenarios.

## Data Sources

Source: Federal Reserve Economic Data (FRED)
https://fred.stlouisfed.org/

The macroeconomic dataset contains three main features:

- State-level unemployment rate
- State-level house price index (HPI) year-over-year growth
- National 30-year mortgage rate

The processed dataset covers all 50 states and Washington, DC, from January 1999 to June 2026, with 16,830 state-month observations.

## Data Processing

The economic indicators are converted into monthly features based on their reporting frequencies. Reporting lags are applied before the macroeconomic data are joined with Freddie Mac loan records by state and month.

A state-to-Federal Reserve district mapping is also provided as an approximate geographic reference.

Historical FRED data may contain revisions, and the state-to-district mapping does not capture all district boundaries within individual states.

## Files

| File | Description |
|---|---|
| build_macro.py | Collects and processes FRED data |
| district_mapping.py | Creates the state-to-Fed district mapping |
| stress_test_1.py | Stress Test 1, outputs in `results/stress_test_1/` |
| plot_macro.py | Visualizes macroeconomic trends |

## Data Outputs

- macro_features.csv
- macro_features.parquet
- state_district_mapping.csv

The processed macroeconomic features are used in the integrated mortgage default modeling pipeline.

## M1 Model Results

The M1 hazard model combines loan characteristics with the three macroeconomic features.

Compared with M0, adding macroeconomic variables improves model calibration. The ratio of predicted to actual defaults decreases from approximately 2.32 to 1.17, while the AUC remains close to 0.75.

## Stress Test 1: Sudden Economic Shock

The stress test compares baseline and adverse economic conditions for December 2025.

The adverse scenario assumes:

- Unemployment rate increases by 3 percentage points.
- House price level decreases by 15%.
- Mortgage rate increases by 2 percentage points.

### Results

| Scenario | Predicted Monthly Default Rate |
|---|---:|
| Baseline | 0.055% |
| Adverse | 0.152% |

The adverse scenario produces approximately 2.8 times the baseline default risk, representing a relative increase of approximately 176%.

These results are model-based estimates under hypothetical economic conditions rather than forecasts of actual future defaults.

## Technologies

- Python
- Pandas
- NumPy
- PySpark
- Parquet
- Matplotlib
- GitHub
