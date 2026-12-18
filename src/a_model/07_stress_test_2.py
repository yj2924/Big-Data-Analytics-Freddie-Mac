import argparse
import importlib.util
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyspark import StorageLevel  # noqa: E402
from pyspark.ml.functions import vector_to_array  # noqa: E402
from pyspark.sql import Window, functions as F  # noqa: E402
from common.spark_utils import get_spark  # noqa: E402

spec = importlib.util.spec_from_file_location("baseline", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                       "05_baseline_models.py"))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

MACRO = ["macro_unemp", "macro_hpi_yoy", "macro_mortgage_rate"]
SCENARIOS = {
    "baseline": {"ur": 0.0, "hpi_yoy": None, "rate": 0.0},
    "adverse": {"ur": 3.0, "hpi_yoy": -10.0, "rate": -0.75},
    "severely adverse": {"ur": 5.5, "hpi_yoy": -20.0, "rate": -1.5},
}
RAMP, TROUGH = 18, 30


def age_columns(df):
    cols = []
    for lo, hi in base.AGE_BUCKETS[1:]:
        name = f"age_{lo}_{hi if hi < 10_000 else 'plus'}"
        df = df.withColumn(name, F.col("loan_age").between(lo, hi).cast("double"))
        cols.append(name)
    return df, cols


def shock_share(h):
    up = np.clip(h / RAMP, 0, 1)
    down = np.clip((h - TROUGH) / (60 - TROUGH), 0, 1)
    return up * (1 - down)


def scenario_paths(start_macro, horizon):
    rows = []
    for name, s in SCENARIOS.items():
        for h in range(1, horizon + 1):
            k = shock_share(h)
            m = start_macro.copy()
            m["macro_unemp"] = m["macro_unemp"] + s["ur"] * k
            m["macro_mortgage_rate"] = m["macro_mortgage_rate"] + s["rate"] * k
            if s["hpi_yoy"] is not None:
                m["macro_hpi_yoy"] = m["macro_hpi_yoy"] * (1 - k) + s["hpi_yoy"] * k
            rows.append(m.assign(scenario=name, h=h))
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--macro", default="results/member_b/macro_features.parquet")
    ap.add_argument("--out", default="results/stress_test_2")
    ap.add_argument("--test-start", default="2016-01-01")
    ap.add_argument("--neg-rate", type=float, default=0.05)
    ap.add_argument("--start", default="", help="first month of the projection (default: last month in the panel)")
    ap.add_argument("--horizon", type=int, default=36)
    ap.add_argument("--cohort", type=int, default=100_000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    spark = get_spark("freddie-stress-test")

    orig = spark.read.parquet(a.parquet.rstrip("/") + "/orig")
    loans = spark.read.parquet(a.model.rstrip("/") + "/loans").select("loan_id", "last_period", "outcome")
    panel = spark.read.parquet(a.model.rstrip("/") + "/panel").select("loan_id", "period", "loan_age", "event",
                                                                      "cur_upb")
    macro = spark.read.parquet(a.macro)
    lf, nums = base.loan_features(orig)
    lf = lf.select(*dict.fromkeys(["loan_id", "state"] + nums + base.CATS))

    pnl = (panel.join(loans, "loan_id")
                .withColumn("label", F.when(F.col("event") == 1, 2.0)
                                      .when((F.col("period") == F.col("last_period"))
                                            & (F.col("outcome") == "prepaid"), 1.0)
                                      .otherwise(0.0))
                .join(lf, "loan_id").join(macro, ["state", "period"], "left")
                .fillna(0.0, subset=MACRO))
    pnl, ages = age_columns(pnl)
    feats = nums + ages + MACRO
    test_start = F.to_date(F.lit(a.test_start))
    train = (pnl.where(F.col("period") < test_start)
                .where((F.col("label") > 0) | (F.rand(seed=7) < a.neg_rate))
                .withColumn("w", F.when(F.col("label") > 0, 1.0).otherwise(1.0 / a.neg_rate))
                .persist(StorageLevel.DISK_ONLY))
    counts = {int(r["label"]): r["count"] for r in train.groupBy("label").count().collect()}
    mdl = base.build_pipeline(feats, base.CATS, weight="w").fit(train)

    probs = lambda df: (df.withColumn("pv", vector_to_array("probability"))
                          .withColumn("p_prepay", F.col("pv")[1]).withColumn("p_default", F.col("pv")[2]))
    test = probs(mdl.transform(pnl.where(F.col("period") >= test_start)))
    cal = (test.groupBy("period").agg(F.count("*").alias("at_risk"),
                                      F.sum((F.col("label") == 2).cast("int")).alias("actual_default"),
                                      F.sum("p_default").alias("expected_default"),
                                      F.sum((F.col("label") == 1).cast("int")).alias("actual_prepay"),
                                      F.sum("p_prepay").alias("expected_prepay"))
               .orderBy("period").toPandas())
    cal.to_csv(os.path.join(a.out, "competing_risk_calibration.csv"), index=False)

    last = pnl.agg(F.max("period")).first()[0]
    start = pd.Timestamp(a.start) if a.start else pd.Timestamp(last) + pd.DateOffset(months=1)
    active = pnl.where(F.col("period") == F.lit(last).cast("date")).where(F.col("label") == 0)
    active = active.join(macro.select("state").distinct(), "state", "left_semi")
    n_active = active.count()
    cohort = (active.sample(fraction=min(1.0, a.cohort / max(n_active, 1)), seed=3)
                    .select("loan_id", "state", "loan_age", "cur_upb", *nums, *base.CATS).persist())
    start_macro = (macro.where(F.col("period") == F.lit(pd.Timestamp(last).date())).toPandas()[["state"] + MACRO])
    paths = spark.createDataFrame(scenario_paths(start_macro, a.horizon))
    grid = (cohort.crossJoin(spark.range(1, a.horizon + 1).withColumnRenamed("id", "h"))
                  .withColumn("loan_age", F.col("loan_age") + F.col("h"))
                  .join(paths, ["state", "h"]))
    grid, _ = age_columns(grid)
    w = Window.partitionBy("scenario", "loan_id").orderBy("h").rowsBetween(Window.unboundedPreceding, 0)
    proj = (probs(mdl.transform(grid))
            .withColumn("log_stay", F.log1p(-(F.col("p_default") + F.col("p_prepay"))))
            .withColumn("surv_prev", F.exp(F.sum("log_stay").over(w) - F.col("log_stay")))
            .withColumn("cum_default", F.sum(F.col("surv_prev") * F.col("p_default")).over(w))
            .withColumn("cum_prepay", F.sum(F.col("surv_prev") * F.col("p_prepay")).over(w)))
    res = (proj.groupBy("scenario", "h")
               .agg((F.sum(F.col("cum_default") * F.col("cur_upb")) / F.sum("cur_upb")).alias("cumulative_default_rate"),
                    (F.sum(F.col("cum_prepay") * F.col("cur_upb")) / F.sum("cur_upb")).alias("cumulative_prepay_rate"),
                    F.avg("cum_default").alias("cumulative_default_rate_loans"))
               .toPandas().sort_values(["scenario", "h"]))
    res["period"] = [(start + pd.DateOffset(months=int(h) - 1)).date() for h in res["h"]]
    res[["scenario", "period", "h", "cumulative_default_rate", "cumulative_prepay_rate",
         "cumulative_default_rate_loans"]].to_csv(os.path.join(a.out, "scenarios.csv"), index=False)

    end = res[res["h"] == a.horizon].set_index("scenario")
    summary = {"train_rows_by_label": {"current": counts.get(0), "prepay": counts.get(1), "default": counts.get(2)},
               "test_predicted_over_actual": {
                   "default": float(cal.expected_default.sum() / cal.actual_default.sum()),
                   "prepay": float(cal.expected_prepay.sum() / cal.actual_prepay.sum())},
               "cohort_month": str(pd.Timestamp(last).date()), "active_loans": n_active, "cohort_loans": cohort.count(),
               "horizon_months": a.horizon, "features": MACRO, "scenarios": SCENARIOS,
               "cumulative_default_at_horizon": end["cumulative_default_rate"].round(5).to_dict(),
               "cumulative_prepay_at_horizon": end["cumulative_prepay_rate"].round(4).to_dict()}
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
