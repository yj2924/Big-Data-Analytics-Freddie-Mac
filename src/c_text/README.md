# Member C (Alisa (Jiayi) He): Beige Book scores, M2, Stress Test 2, dashboard

* Fed Beige Book district reports → Gemini scores for housing, labor and credit
* Six `bb_*` features → M2, placebo tests and bootstrap intervals
* Also Stress Test 2, the full-vintage runs and the dashboard

## Data

* 232 issues (1998-01 to 2026-11) × 12 districts = 2,784 reports, 3.2M words
* Source: [Minneapolis Fed archive](https://www.minneapolisfed.org/beige-book-reports/)
* One problem page: 2002-04 Minneapolis has no release date in its text
* Output: `data/beige_book/beige_book_reports.parquet` (git-ignored)
* Counts: `results/beige_book/volume.json`

## Steps

```bash
pip install -r requirements.txt
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=<project-id> BB_BUCKET=gs://<bucket>

python src/c_text/01_scrape_beige_book.py                 # 1. scrape all issues (resumable)
python src/c_text/02_score_llm.py batch-submit            # 2. score on Vertex AI batch
python src/c_text/02_score_llm.py batch-collect
python src/c_text/02_score_llm.py assemble                #    -> data/beige_book/scores_main.parquet
python src/c_text/03_build_bb_features.py --scores data/beige_book/scores_main.parquet \
  --state-map src/c_text/state_to_district.csv \
  --out data/beige_book/bb_features.parquet               # 3. state × month features (--placebo for controls)
python src/c_text/04_validate.py fred                     # 4. checks against FRED
python src/c_text/07_merge_features.py                    # 7. FRED + bb_* in one file
python src/a_model/05_baseline_models.py --parquet <parquet> --model <model> --tag final \
  --extra-features data/extra_features/extra_features.parquet --feature-sets M0,M1,M2 --skip-loan-level
python src/c_text/05_ablation.py --compare "M1 -> M2=<run>/hazard_month_hist.parquet:M1,<run>/hazard_month_hist.parquet:M2"
python src/c_text/08_word_count.py                        # 8. word-count baseline
python src/c_text/06_update.py                            # 6. scrape and score a new issue (~$0.04)
```

**Scoring**
* `gemini-3.8-flash`, temperature 0, seed 6893
* Each topic gets `discussed`, a score from −2 to +2 (change since the last report) and a quote of at most 30 words
* No date or district in the prompt
* The prompt hash is stored with every score
* All 2,784 reports cost $4.80

**Features**
* Three scores and their changes since the last issue
* Each month uses the latest issue released before it
* The 14 states that span two districts go to their main district (`state_to_district.csv`)

**Bootstrap**
* `src/common/month_hist.py` reduces each model's test predictions to monthly histograms in Spark
* `05_ablation.py` resamples test months in 6-month blocks, 2,000 times

## Results

**Score checks**
* Missing (`discussed = false`): housing 1.6%, labor 0.9%, credit 11.7%
* Quotes found in the report text: 99.7–99.8%
* Same-model re-run of 100 reports: 98.7% identical
* Second model (`gemini-3.5-flash-lite`) on the same reports: 87% identical
* All re-scores within 1 point
* National FRED (Spearman):
  * Labor vs unemployment change −0.55, vs payrolls +0.69
  * Housing vs starts +0.41
  * Credit vs loan standards −0.67
* The LLM beats the word-count baseline on 5 of 6 series

**M2 − M1 AUC change, 95% CI** (`results/beige_book/ablation.csv`)

| Window | Real text | Districts shuffled | Issue order shuffled |
|---|---|---|---|
| Whole test, 2016-01 to 2026-06 | −0.0016 (−0.0036, +0.0001) | −0.0016 (−0.0033, −0.0002) | −0.0001 (−0.0003, +0.0002) |
| COVID, 2020-03 to 2021-12 | −0.0050 (−0.0067, +0.0012) | −0.0041 (−0.0058, +0.0004) | 0.0000 |
| Rate hikes, 2022-03 to 2023-12 | +0.0010 (+0.0005, +0.0021) | −0.0008 (−0.0021, +0.0008) | 0.0000 |

* The Beige Book adds no stable gain beyond FRED
* The only gain is during the rate hikes, and it disappears when districts are shuffled

## Stress Test 2 (`src/a_model/07_stress_test_2.py`)

* Competing risks: current, prepay, default, with the M1 features
* 99,861 loans active in June 2026, 36 months, weighted by balance
* The shock builds over 18 months, stays full to month 30, then fades

```bash
python src/a_model/07_stress_test_2.py --parquet <parquet> --model <model>   # -> results/stress_test_2/
```

| Scenario | Unemployment | House-price growth | Mortgage rate | 36-month default |
|---|---|---|---|---|
| Baseline | June 2026 | June 2026 | June 2026 | 1.75% |
| Adverse | +3 pp | to −10% | −0.75 pp | 3.55% (2.0×) |
| Severely adverse | +5.5 pp | to −20% | −1.5 pp | 6.39% (3.7×) |

* Backtest 2016–2026: predicted / actual defaults 1.18

## Full vintages (2006, 2012, 2020)

* 473M loan-months, run on a laptop and on Dataproc (3 × n2-highmem-4, about $2)
* AUC 0.70 for M0, M1 and M2
* Predicted / actual: M0 3.73, M1 2.12, M2 2.27
* Same pattern as the sample

## Dashboard

* Live: https://mortgage-beige-book.streamlit.app

```bash
pip install -r src/dashboard/requirements.txt
streamlit run src/dashboard/app.py
```

## Limits

* No hand scoring of the LLM scores
* The Beige Book is by district, not by state
* FRED values are revised, not real-time
