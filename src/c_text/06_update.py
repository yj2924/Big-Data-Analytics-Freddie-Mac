import argparse
import os
import subprocess
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TOPICS = ["housing", "labor", "credit"]


def run(name, script, args, seconds):
    t = time.time()
    print(f"\n=== {name} ===", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, script), *args], check=True)
    seconds[name] = time.time() - t


def show_new(scores, new_issues):
    s = scores.sort_values(["district_num", "release_date"])
    issues = s.groupby("issue")["release_date"].first().sort_values()
    nat = s.groupby("issue")[TOPICS].mean().loc[issues.index]
    for issue in new_issues:
        prev = issues.index[issues.index.get_loc(issue) - 1]
        print(f"\nIssue {issue}, released {issues[issue]:%Y-%m-%d}: 12-district average (previous issue {prev})")
        for t in TOPICS:
            print(f"  {t:8s} {nat.loc[issue, t]:+.2f}  ({nat.loc[issue, t] - nat.loc[prev, t]:+.2f})")
        chg = s.groupby("district_num")[TOPICS].diff()
        cur = s.assign(**{f"{t}_chg": chg[t] for t in TOPICS})
        cur = cur[cur["issue"] == issue].set_index("district_code")
        print("  by district (change since that district's previous issue):")
        print(cur[[c for t in TOPICS for c in (t, f"{t}_chg")]].to_string(float_format=lambda v: f"{v:+.0f}", na_rep="n/d"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=pd.Timestamp.today().year, help="year to re-check for new issues")
    ap.add_argument("--check", action="store_true", help="scrape and list new reports, no model call")
    ap.add_argument("--out", default="data/beige_book")
    ap.add_argument("--results", default="results/beige_book")
    ap.add_argument("--state-map", default=os.path.join(HERE, "state_to_district_draft.csv"))
    ap.add_argument("--engine", choices=["spark", "pandas"], default="spark", help="feature step: Spark SQL or pandas")
    a = ap.parse_args()
    if not a.check and not os.environ.get("GOOGLE_CLOUD_PROJECT"):
        sys.exit("set GOOGLE_CLOUD_PROJECT first (or use --check)")
    if not a.check and a.engine == "spark":
        if not os.environ.get("JAVA_HOME"):
            sys.exit("Spark needs JAVA_HOME set to Java 17-21 (or use --engine pandas)")
        os.environ.setdefault("SPARK_MASTER", "local[*]")

    seconds, start = {}, time.time()
    reports = os.path.join(a.out, "beige_book_reports.parquet")
    run("scrape", "01_scrape_beige_book.py", ["--start-year", str(a.year), "--out", a.out, "--results", a.results],
        seconds)

    d = pd.read_parquet(reports, columns=["issue", "release_date", "district_num", "district_code"])
    d = d[d["district_num"].between(1, 12)]
    raw = os.path.join(a.out, "scores_raw", "main")
    done = {f[:-5] for f in os.listdir(raw) if f.endswith(".json")}
    new = d[~(d["issue"] + "-" + d["district_code"]).isin(done)]
    latest = d["release_date"].max()
    if new.empty:
        print(f"\nNo new reports. Latest issue {d.loc[d['release_date'] == latest, 'issue'].iloc[0]}, "
              f"released {latest:%Y-%m-%d}.")
        return
    new_issues = sorted(new["issue"].unique())
    print(f"\n{len(new)} new reports in issue(s) {', '.join(new_issues)}")
    if a.check:
        print("--check: stopping before the model call")
        return

    run("score", "02_score_llm.py", ["online", "--reports", reports, "--out", a.out], seconds)
    run("assemble", "02_score_llm.py", ["assemble", "--reports", reports, "--out", a.out], seconds)
    end = (latest + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")
    scores = os.path.join(a.out, "scores_main.parquet")
    run("features", "03_build_bb_features.py", ["--scores", scores, "--state-map", a.state_map, "--end", end,
                                                "--engine", a.engine,
                                                "--out", os.path.join(a.out, "bb_features.parquet")], seconds)

    s = pd.read_parquet(scores)
    s["release_date"] = pd.to_datetime(s["release_date"])
    show_new(s, new_issues)
    print("\nSeconds per step: " + ", ".join(f"{k} {v:.0f}" for k, v in seconds.items())
          + f" | total {time.time() - start:.0f}. Reload the dashboard to see the new issue.")


if __name__ == "__main__":
    main()
