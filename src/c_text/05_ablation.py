import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.month_hist import compare

DEFAULT_WINDOWS = ["COVID 2020-21=2020-03-01:2021-12-01", "rate hikes 2022-23=2022-03-01:2023-12-01"]


def load(spec, cache):
    path, model = spec.rsplit(":", 1)
    if path not in cache:
        cache[path] = pd.read_parquet(path)
    h = cache[path]
    h = h[h["model"] == model]
    if h.empty:
        sys.exit(f"no model {model} in {path}")
    return h.assign(period=pd.to_datetime(h["period"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", action="append", required=True, help="NAME=BASE_FILE:MODEL,NEW_FILE:MODEL")
    ap.add_argument("--window", action="append", default=None, help="NAME=YYYY-MM-DD:YYYY-MM-DD (sub-period)")
    ap.add_argument("--block", type=int, default=6, help="months per bootstrap block (6 keeps autocorrelation)")
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--out", default="results/beige_book")
    a = ap.parse_args()

    windows = [("whole test period", None)]
    for w in (a.window if a.window is not None else DEFAULT_WINDOWS):
        name, rng = w.split("=")
        windows.append((name, tuple(rng.split(":"))))
    cache, res, rows = {}, [], []
    for c in a.compare:
        name, specs = c.split("=", 1)
        base, new = (load(s, cache) for s in specs.split(","))
        for wname, months in windows:
            r = compare(base, new, B=a.resamples, block=a.block, months=months)
            res.append({"comparison": name, "window": wname, **r})
            for m in ("auc", "ks", "brier", "pred_over_actual"):
                x = r[m]
                rows.append({"comparison": name, "window": wname, "metric": m, "base": x["base"], "new": x["new"],
                             "diff": x["diff"], "ci_low": x["ci95"][0], "ci_high": x["ci95"][1],
                             "share_new_better": x["share_new_better"], "months": r["months"], "events": r["events"]})
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "ablation.json"), "w") as f:
        json.dump(res, f, indent=1)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(a.out, "ablation.csv"), index=False)
    show = tab.assign(ci=lambda t: t.apply(lambda r: f"[{r.ci_low:+.3g}, {r.ci_high:+.3g}]", axis=1),
                      diff=lambda t: t["diff"].map(lambda v: f"{v:+.3g}"))
    print(show[["comparison", "window", "metric", "base", "new", "diff", "ci", "share_new_better", "months"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
