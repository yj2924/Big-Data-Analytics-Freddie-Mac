import argparse
import io
import os
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

STATES = ["AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DC", "DE", "FL", "GA", "GU", "HI", "IA", "ID", "IL", "IN",
          "KS", "KY", "LA", "MA", "MD", "ME", "MI", "MN", "MO", "MS", "MT", "NC", "ND", "NE", "NH", "NJ", "NM",
          "NV", "NY", "OH", "OK", "OR", "PA", "PR", "RI", "SC", "SD", "TN", "TX", "UT", "VA", "VI", "VT", "WA",
          "WI", "WV", "WY"]
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
UR_LAG, HPI_LAG, RATE_LAG = 2, 3, 1


def fred(series, cache):
    path = os.path.join(cache, f"{series}.csv")
    if not os.path.exists(path):
        req = urllib.request.Request(URL.format(series), headers={"User-Agent": "Mozilla/5.0"})
        for attempt in range(3):
            try:
                body = urllib.request.urlopen(req, timeout=60).read()
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                time.sleep(5)
        else:
            raise SystemExit(f"could not download {series}")
        with open(path, "wb") as f:
            f.write(body)
    s = pd.read_csv(path)
    s.columns = ["date", "value"]
    s["date"] = pd.to_datetime(s["date"])
    return pd.to_numeric(s["value"], errors="coerce").set_axis(s["date"]).dropna()


def monthly(s, lag, months):
    m = s.resample("MS").mean()
    m.index = m.index + pd.DateOffset(months=lag)
    return m.reindex(months.union(m.index)).ffill().reindex(months)


def quarterly(s, lag_after_quarter_end, months):
    q = s.copy()
    q.index = q.index + pd.DateOffset(months=3 + lag_after_quarter_end)
    return q.resample("MS").last().reindex(months.union(q.index)).ffill().reindex(months)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="1998-01-01")
    ap.add_argument("--end", default="2026-12-01")
    ap.add_argument("--cache", default="data/b_macro/fred_cache")
    ap.add_argument("--out", default="data/b_macro/macro_features.parquet")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    months = pd.date_range(a.start, a.end, freq="MS")
    early = pd.date_range(pd.Timestamp(a.start) - pd.DateOffset(years=2), a.end, freq="MS")

    rate = monthly(fred("MORTGAGE30US", a.cache), RATE_LAG, early)
    nat_ur = monthly(fred("UNRATE", a.cache), UR_LAG, early)
    nat_hpi = quarterly(fred("USSTHPI", a.cache), HPI_LAG, early)

    frames, fallback = [], []
    for st in STATES:
        ur, hpi = fred(f"{st}UR", a.cache), fred(f"{st}STHPI", a.cache)
        ur = monthly(ur, UR_LAG, early) if ur is not None else None
        hpi = quarterly(hpi, HPI_LAG, early) if hpi is not None else None
        if ur is None or ur.loc[a.start:].isna().any():
            ur = ur.combine_first(nat_ur) if ur is not None else nat_ur
            fallback.append(f"{st} unemployment")
        if hpi is None or hpi.loc[a.start:].isna().any():
            hpi = hpi.combine_first(nat_hpi) if hpi is not None else nat_hpi
            fallback.append(f"{st} house prices")
        frames.append(pd.DataFrame({
            "state": st, "period": early,
            "macro_unemployment": ur.values,
            "macro_unemployment_chg12": (ur - ur.shift(12)).values,
            "macro_hpi_yoy": (np.log(hpi) - np.log(hpi.shift(12))).values,
            "macro_mortgage_rate": rate.values,
            "macro_mortgage_rate_chg12": (rate - rate.shift(12)).values,
            "hpi_level": hpi.values,
        }))
    out = pd.concat(frames)
    out = out[out["period"] >= pd.Timestamp(a.start)].reset_index(drop=True)
    cols = [c for c in out.columns if c.startswith("macro_")] + ["hpi_level"]
    if out[cols].isna().any().any():
        raise SystemExit(f"missing values left:\n{out[cols].isna().sum()}")
    if out.duplicated(["state", "period"]).any():
        raise SystemExit("duplicate state x month rows")
    out["period"] = out["period"].dt.date
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out.to_parquet(a.out, index=False)
    print(f"{len(out)} rows, {out['state'].nunique()} states, {out['period'].min()} to {out['period'].max()} -> {a.out}")
    print("national series used for: " + (", ".join(fallback) or "none"))
    print(out[cols].describe().T[["mean", "std", "min", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
