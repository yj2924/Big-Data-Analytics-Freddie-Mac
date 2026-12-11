import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

TOPICS = ["housing", "labor", "credit"]


def apply_placebo(s: pd.DataFrame, kind: str, seed: int) -> pd.DataFrame:
    if kind == "none":
        return s
    rng = np.random.default_rng(seed)
    s = s.copy()
    key = "issue" if kind == "shuffle_district" else "district_num"
    for _, idx in s.groupby(key).groups.items():
        perm = rng.permutation(len(idx))
        s.loc[idx, TOPICS] = s.loc[idx, TOPICS].to_numpy()[perm]
    return s


def build(scores: pd.DataFrame, state_map: pd.DataFrame, start: str, end: str,
          placebo: str = "none", seed: int = 7, levels_only: bool = False) -> pd.DataFrame:
    s = scores[scores["district_num"].between(1, 12)].copy()
    s["release_date"] = pd.to_datetime(s["release_date"])
    s = apply_placebo(s.sort_values(["district_num", "release_date"]).reset_index(drop=True), placebo, seed)
    s = s.sort_values(["district_num", "release_date"])
    feats = {f"bb_{t}": s[t].astype(float) for t in TOPICS}
    if not levels_only:
        for t in TOPICS:
            feats[f"bb_{t}_chg"] = s.groupby("district_num")[t].diff().astype(float)
    s = pd.concat([s[["issue", "release_date", "district_num"]], pd.DataFrame(feats, index=s.index)], axis=1)

    months = pd.DataFrame({"period": pd.date_range(start, end, freq="MS")})
    issues = (s[["issue", "release_date"]].drop_duplicates("issue").sort_values("release_date"))
    m2i = pd.merge_asof(months, issues, left_on="period", right_on="release_date",
                        direction="backward", allow_exact_matches=False)
    if m2i["issue"].isna().any():
        first = m2i.loc[m2i["issue"].isna(), "period"].min().date()
        raise SystemExit(f"no Beige Book issue released before {first}: scrape an earlier year")

    dm = m2i[["period", "issue"]].merge(s.drop(columns="release_date"), on="issue")
    out = state_map[["state", "district_num"]].merge(dm, on="district_num").drop(columns=["district_num", "issue"])
    out["period"] = out["period"].dt.date
    cols = ["state", "period"] + [c for c in out.columns if c.startswith("bb_")]
    return out[cols].sort_values(["state", "period"]).reset_index(drop=True)


def build_spark(scores: pd.DataFrame, state_map: pd.DataFrame, start: str, end: str,
                placebo: str = "none", seed: int = 7, levels_only: bool = False) -> pd.DataFrame:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from common.spark_utils import get_spark
    s = scores[scores["district_num"].between(1, 12)].copy()
    s["release_date"] = pd.to_datetime(s["release_date"]).dt.date
    s = apply_placebo(s.sort_values(["district_num", "release_date"]).reset_index(drop=True), placebo, seed)
    spark = get_spark("bb_features")
    cols = ["issue", "release_date", "district_num"] + TOPICS
    spark.createDataFrame(s[cols].astype({t: float for t in TOPICS})).createOrReplaceTempView("scores")
    spark.createDataFrame(state_map[["state", "district_num"]]).createOrReplaceTempView("state_map")
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bb_features.sql")) as f:
        sql = f.read().format(start=start, end=end)
    out = spark.sql(sql).toPandas()
    want = pd.date_range(start, end, freq="MS")
    if out["period"].nunique() < len(want):
        first = min(set(want.date) - set(out["period"]))
        raise SystemExit(f"no Beige Book issue released before {first}: scrape an earlier year")
    if levels_only:
        out = out.drop(columns=[c for c in out.columns if c.endswith("_chg")])
    return out.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--state-map", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default="1999-01-01")
    ap.add_argument("--end", default="2026-06-01")
    ap.add_argument("--test-start", default="2016-01-01", help="only used for the summary counts")
    ap.add_argument("--placebo", choices=["none", "shuffle_district", "shuffle_time"], default="none")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--levels-only", action="store_true", help="3 features instead of 6")
    ap.add_argument("--engine", choices=["pandas", "spark"], default="pandas", help="spark: the join in Spark SQL")
    a = ap.parse_args()

    scores = pd.read_parquet(a.scores)
    smap = pd.read_csv(a.state_map, dtype={"state": str}, comment="#")
    feats = (build_spark if a.engine == "spark" else build)(scores, smap, a.start, a.end, a.placebo, a.seed,
                                                           a.levels_only)
    if feats.duplicated(["state", "period"]).any():
        raise SystemExit("duplicate state x month rows: check the state map (one district per state)")
    feats.to_parquet(a.out, index=False)

    s = scores[scores["district_num"].between(1, 12)].copy()
    s["release_date"] = pd.to_datetime(s["release_date"])
    ts, start, end = pd.Timestamp(a.test_start), pd.Timestamp(a.start), pd.Timestamp(a.end)
    rel = s.drop_duplicates("issue").sort_values("release_date")["release_date"]
    def used(lo, hi):
        first = rel[rel < lo].max()
        return int(((s["release_date"] >= first) & (s["release_date"] < hi)).sum())
    summary = {"rows": len(feats), "states": int(feats["state"].nunique()), "months": int(feats["period"].nunique()),
               "features": [c for c in feats.columns if c.startswith("bb_")], "placebo": a.placebo,
               "district_issues_train": used(start, ts), "district_issues_test": used(ts, end + pd.offsets.MonthBegin(1))}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
