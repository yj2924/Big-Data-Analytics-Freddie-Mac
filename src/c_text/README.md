# Member C (Alisa (Jiayi) He): Beige Book text → LLM scores

## Step 1: scrape (`01_scrape_beige_book.py`)

Downloads every Fed Beige Book district report from the Minneapolis Fed archive
(`https://www.minneapolisfed.org/beige-book-reports/{YYYY}/{YYYY}-{MM}-{code}`), 1998 to today.
1998 is included so January 1999 loan-months can use the last 1998 issue.

```bash
python src/c_text/01_scrape_beige_book.py                     # full run, ~15 min, resumable
python src/c_text/01_scrape_beige_book.py --start-year 2024   # only re-check recent years
```

* Issues are found by trying each month (404 = no issue). The found months are cached in `data/beige_book/issues.csv`.
  The current year is re-checked on every run, so new issues get appended (Velocity).
* Raw pages go to `data/beige_book/raw/` (git-ignored). A rerun downloads only the missing pages.
* If an archive page is missing or empty, the scraper takes that district's section from the Board's one-page
  issue (`federalreserve.gov/monetarypolicy/beigebook/beigebookYYYYMM.htm`). This was needed for 2016-04
  Minneapolis and Dallas.
* If two districts of one issue have identical text, the archive served one district's report on another's
  page. Each is then checked against the Board page and replaced where it differs. This fixed 2016-07
  San Francisco, whose archive page holds Richmond's report.
* A run for some years (`--start-year`) re-checks only those years but always rebuilds the table from every
  issue found so far.
* Result of the Nov 8 run: 231 issues (1998-01 to 2026-10), all 12 districts in every issue,
  2,772 district reports, 3.2M words, one release date per issue.
* Output `data/beige_book/beige_book_reports.parquet` has one row per issue × district (12 districts + national
  summary `district_num = 0`):
  * `issue`, `release_date`
  * `district_num`, `district_code`, `district`
  * `url`, `text`, `n_words`
  * `sections`: JSON list of `{heading, text}`
* Results for the 3Vs slide (committed): `results/beige_book/volume.json`, `coverage_by_year.csv` and
  `problems.csv` (pages with a missing date or very short text).

Things the next steps must handle:
* **Use `release_date`, not `issue`, for the as-of join.** A loan-month `period` gets the latest issue with
  `release_date < period`.
* Section headings were standardized in January 2017. Earlier headings vary by district
  ("Real Estate and Construction", "Construction and Real Estate", "Housing", "Banking", "Financial Institutions", ...),
  so map headings to topics with keywords, or give the LLM the whole report.

## Step 2: LLM scoring (`02_score_llm.py`, draft)

Gemini (`gemini-3.8-flash`, a stable model; `--model` to change, one model per run) scores each district
report: housing, labor and credit from −2 to +2, plus a `discussed` flag and a short evidence quote, returned
as JSON constrained by a schema.

The model runs on Vertex AI in our Google Cloud project (`--backend vertex`, the default), billed to the project.
The Gemini API free tier (`--backend aistudio`, key in `GEMINI_API_KEY`) allows only 20 requests per day per model.

```bash
pip install google-genai                             # once
gcloud auth application-default login                # once, with the account that owns the project
export GOOGLE_CLOUD_PROJECT=<project-id> BB_BUCKET=gs://<bucket>
python src/c_text/02_score_llm.py dry-run            # prompt, example request, cost estimate (no API call)
python src/c_text/02_score_llm.py pilot --n 20       # 20 stratified reports, one request at a time
python src/c_text/02_score_llm.py online             # only the not-yet-scored reports, one at a time (new issues)
python src/c_text/02_score_llm.py batch-submit       # remaining reports as one Vertex batch job (half price)
python src/c_text/02_score_llm.py batch-collect      # waits, downloads the output from the bucket
python src/c_text/02_score_llm.py assemble           # -> data/beige_book/scores_main.parquet
```

* The batch input is one JSONL file in the bucket (28.5 MB for all 2,772 reports; Vertex allows 1 GB).
  Each request is built by the SDK's own converter from the same settings as the pilot. Output lines are
  matched back to reports by the echoed request text (all 2,772 texts are distinct).
* temperature 0 and a fixed seed. Stability is still measured by re-scoring a sample under `--run rerun1`.
* The prompt and schema are frozen; `PROMPT_VERSION` (a hash of both) and the model id are stored with every score.
* The request carries only the report text, with no date and no district name, to limit hindsight.
* `quote_ok` checks each evidence quote against the report text. The model sometimes joins exact sentences
  with "...", so each piece is checked on its own.
* Pilot (20 reports, 17 via the Gemini API free tier, 3 via Vertex): 58/58 quotes found in the report text,
  2 topic slots not discussed, about 1,720 input and 560 output tokens per report (390 of them thinking).
  Measured cost for all 2,772 reports: $9.51 standard, $4.76 by batch. `gemini-3.8-flash` prices double on
  2027-01-01, after our deadline.
* The free tier stops after 20 requests per day; `pilot` then exits and keeps what it saved.

## Step 3: features for the M2 ablation (`03_build_bb_features.py`, draft)

District × issue scores → state × month `bb_housing`, `bb_labor`, `bb_credit` (+ `_chg`). Each month uses the
latest issue released before it. `--placebo shuffle_district|shuffle_time` builds the shuffled control.
Tested on synthetic scores over the real 231-issue grid: 54 states × 330 months, every Ohio month matches a
brute-force as-of lookup, `period` is a DATE. The state map `state_to_district_draft.csv` is a draft for B.

`--engine spark` runs the same join in Spark SQL (`bb_features.sql`: window `LAG` for the changes, `max_by` for
the latest issue released before each month). On the real scores it gives exactly the pandas table, also for both
placebos and `--levels-only`. Local Spark needs `JAVA_HOME` set to Java 17-21 (Java 20 works here).

## Step 4: validation (`04_validate.py`)

```bash
python src/c_text/04_validate.py sample --scorers A,B,C   # 100 reports, 20 scored by everyone, blind pages
python src/c_text/02_score_llm.py batch-submit --run rerun1 --keys data/beige_book/validation/sample_keys.txt
python src/c_text/02_score_llm.py batch-collect --run rerun1 && python src/c_text/02_score_llm.py assemble --run rerun1
python src/c_text/04_validate.py fred                     # FRED comparison, no API key
python src/c_text/04_validate.py report                   # after the hand scores are saved
```

* **Hand scores.** `data/beige_book/validation/hand_scoring_<A|B|C>.html` opens in any browser (no server).
  It shows the model's own scale and topic definitions, one report at a time, with no date, district or
  model score. Answers save in that browser. **Download CSV** gives `hand_scores_<scorer>.csv`; put it in
  `data/beige_book/validation/`. **Load CSV** continues from a downloaded file.
  The sample has 20 reports per era, all 12 districts, none from the pilot. 20 reports go to all three scorers
  (human vs human), the other 80 are split (about 47 reports per person).
* **Report.** LLM vs hand and hand vs hand: exact agreement, agreement within 1 point, quadratic-weighted
  kappa with a bootstrap 95% CI over reports. "Not discussed" counts as 0, as in the M2 features. Also run
  `main` vs `rerun1` for stability. Output `results/beige_book/validation.json` and `validation_agreement.csv`.
* **FRED.** Spearman correlations with the 3-month change before each release. National: the 12-district
  average per issue. District: the average over the district's states, pooled and within issue (each issue's
  mean removed, so only differences between districts count). Output `results/beige_book/validation_fred.json`.

| FRED check (Spearman ρ) | housing | labor | credit |
|---|---|---|---|
| National, per issue | starts +0.41, Case-Shiller +0.38 | unemployment −0.55, payrolls +0.69 | mortgage delinquency −0.55, SLOOS tightening −0.67 |
| District, pooled | permits +0.17 | state unemployment −0.43 | no state series |
| District, within issue | permits +0.02 (p 0.34) | state unemployment −0.06 (p 0.002) | no state series |

All signs are as expected. The scores track the national cycle well. Differences between districts in the
same issue (about half of the score variance) line up only weakly with state data, so the `shuffle_district`
placebo is the key test of whether M2 gains from geography or only from timing.

**Lead-lag** (`04_validate.py leadlag`, `results/beige_book/leadlag.png`): the same correlations with the FRED
change shifted from 12 months before to 12 months after each report.
* Home prices (Case-Shiller): ρ peaks 3 months after the report (+0.49, vs +0.38 at 0) and stays near +0.4 a
  year later, while the months before the report correlate weakly. The housing score moves before prices.
* Banks' lending standards (SLOOS): about flat from 0 to +3 months (+0.67, +0.69).
* Labor (payrolls, unemployment) and housing starts: peak at 0, coincident.
* Mortgage delinquency: broad, about +0.55 from −6 to +3 months (a slow series).
* Differences between districts within an issue: below 0.06 at every lag.
* These use final FRED values. In real time several series appear weeks to months after the period they
  cover, so the Beige Book is earlier still. 3-month changes are persistent, so part of a lead is momentum.

## Step 5: M2 vs M1 with confidence intervals (`05_ablation.py`, `src/common/month_hist.py`)

The TA asked for the M2 − M1 interval from resampling test months. The hazard test set has tens of millions of
loan-months, so each model's test predictions are reduced in Spark to a per-month histogram
(`spark_month_hist`: one row per month × label × bin of log10 p, with n, Σp, Σp²). AUC, KS, Brier and
predicted/actual for any resample of months follow from sums of these rows.

```bash
python src/c_text/05_ablation.py \
  --compare "M1 -> M2=results/models_sample/hazard_month_hist.parquet:M1,results/models_sample/hazard_month_hist.parquet:M2" \
  --compare "M1 -> M2 shuffled districts=results/models_sample/hazard_month_hist.parquet:M1,results/models_sample_shuffle_district/hazard_month_hist.parquet:M2" \
  --compare "M1 -> M2 shuffled time=results/models_sample/hazard_month_hist.parquet:M1,results/models_sample_shuffle_time/hazard_month_hist.parquet:M2"
```

* Paired moving-block bootstrap over test months (6-month blocks, 2,000 resamples): both models get the same
  resampled months. Output: difference, 95% CI and share of resamples where the new model is better, for the
  whole test period and for COVID 2020-21 and the 2022-23 rate hikes (`--window` to change).
* Checks: on 3.8M synthetic loan-months, histogram metrics match exact sklearn values (AUC within 0.00002,
  KS within 0.0006, Brier and predicted/actual equal). A real added signal gives a CI well above 0; a pure-noise
  feature gives a CI around 0. The Spark and pandas histograms are identical (local Spark on Java 20).
* Needs from Member A's `05_baseline_models.py`: the placebo runs with `bb_features_shuffle_district.parquet` /
  `bb_features_shuffle_time.parquet` in their own output folders, and these lines to save `hazard_month_hist.parquet`:

```python
from common.month_hist import spark_month_hist
hists.append(spark_month_hist(scored).toPandas().assign(model=name))      # in the hazard loop, after `scored`
pd.concat(hists).to_parquet(os.path.join(out, "hazard_month_hist.parquet"), index=False)   # after the loop
```

## Step 6: new issues (`06_update.py`)

The Fed publishes 8 issues a year, two weeks before each FOMC meeting. One command takes a new issue through
scrape → score → features, running each step's own script on only what is new.

```bash
python src/c_text/06_update.py --check     # scrape this year, list the new reports (no model call)
python src/c_text/06_update.py             # also score them online and rebuild bb_features.parquet
```

* The 12 new reports are scored one request at a time (`02_score_llm.py online`, about $0.04 per issue), with
  the same model, prompt and settings as the main run. `online` refuses more than 36 new reports; a larger
  backlog goes to a batch job.
* The features are rebuilt in Spark SQL (`--engine pandas` to skip Spark) and extended to the first month after
  the newest release.
* The script prints the new issue's scores, the change since the previous issue and the seconds per step.
  Tested on a copy of the data with the October 2026 scores removed: 26 seconds without the model call (Spark
  start-up is most of it), and the same features as the pandas run.
* First real run, the November 25, 2026 issue (run at 2:35 pm ET, when the archive page first answered): 104 seconds in all (scrape 11,
  scoring 75, assemble 3, Spark SQL features 15), $0.044, 36/36 evidence quotes found in the text.
* The dashboard reloads the data when the files change and shows the latest issue at the top.

## Next
* Hand scoring by A, B and C, then `04_validate.py report`.
* Merge the step 3 output with B's `macro_*` table into the single `--extra-features` file Member A's model reads.
