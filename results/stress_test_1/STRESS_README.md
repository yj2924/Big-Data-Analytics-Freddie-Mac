# Stress test (Member B stress_test_1.py, run 2026-12-08)

1. Portfolio: all loans at risk in 2025-12 in the sample panel with a macro match
   (341,980 of 342,332; the rest are in territories outside the 51-state macro table).
2. Model: hazard M1 refit by stress_test_1.py (same split and sampling as 05_baseline_models.py).
3. Adverse scenario: unemployment +3 pp, house prices -15%, mortgage rate +2 pp.
4. Baseline: mean monthly PD 0.055%, 187 expected defaults in the month (actual: 205).
5. Adverse: mean monthly PD 0.152%, 521 expected defaults, 2.79x baseline (2.69x to 2.85x across states).
6. Highest adverse PD: FL, NV, AZ, LA, NH.
