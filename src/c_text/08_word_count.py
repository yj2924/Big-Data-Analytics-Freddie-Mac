import argparse
import contextlib
import importlib.util
import io
import json
import os
import re
import tempfile

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("validate", os.path.join(HERE, "04_validate.py"))
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)
TOPICS = V.TOPICS

TOPIC_WORDS = {
    "housing": r"hous(?:e|es|ing)|homes?|homebuild\w*|home-?buy\w*|residential|realtors?|mortgages?|apartments?|condo\w*|rents?",
    "labor": r"employ(?:ment|ers?|ees?)|jobs?|hir(?:e|es|ed|ing)|labor|workers?|staff\w*|layoffs?|payrolls?|wages?|workforce",
    "credit": r"loans?|lend(?:ing|ers?)|credit|bank(?:s|ers?|ing)|borrow\w*|delinquen\w*|defaults?",
}
UP = (r"increas\w*|rise|rises|rising|rose|risen|grew|grow|grows|growing|growth|gain\w*|strong\w*|strength\w*|improv\w*|"
      r"expan\w*|higher|up|robust|brisk|solid|healthy|accelerat\w*|pick(?:ed|ing)? up|rebound\w*|recover\w*|firm|firmed|"
      r"good|better|favorable|upbeat|optimis\w*|boost\w*|climb\w*")
DOWN = (r"decreas\w*|declin\w*|fall|falls|falling|fell|fallen|drop\w*|weak\w*|slow\w*|soft\w*|lower\w*|down|downturn|"
        r"contract(?:ed|ing|ion)|deteriorat\w*|sluggish\w*|reduc\w*|cut|cuts|cutting|cutbacks?|poor\w*|worse\w*|"
        r"depressed|stagnant|subdued|diminish\w*|shrink\w*|shrank|pessimis\w*|loss|losses|layoffs?|languish\w*")
RX = {k: re.compile(rf"\b(?:{p})\b", re.I) for k, p in {**TOPIC_WORDS, "up": UP, "down": DOWN}.items()}


def score_text(text):
    out = {}
    sents = re.split(r"(?<=[.!?;])\s+|\n+", text)
    for t in TOPICS:
        hit = [s for s in sents if RX[t].search(s)]
        up = sum(len(RX["up"].findall(s)) for s in hit)
        down = sum(len(RX["down"].findall(s)) for s in hit)
        out[t] = (up - down) / max(up + down, 1) if hit else np.nan
    return out


def fred_check(scores, a):
    with tempfile.TemporaryDirectory() as tmp:
        os.symlink(os.path.abspath(os.path.join(a.out, "fred_cache")), os.path.join(tmp, "fred_cache"))
        scores.to_parquet(os.path.join(tmp, "scores_main.parquet"))
        with contextlib.redirect_stdout(io.StringIO()):
            V.cmd_fred(argparse.Namespace(out=tmp, results=tmp, state_map=a.state_map), None)
        return json.load(open(os.path.join(tmp, "validation_fred.json")))


def house_prices(nat, cache):
    v = pd.read_csv(os.path.join(cache, "CSUSHPISA.csv"))
    v = pd.Series(100 * np.log(pd.to_numeric(v.iloc[:, 1], errors="coerce").values),
                  index=pd.to_datetime(v.iloc[:, 0]).dt.to_period("M"))
    t = nat.index.to_period("M")
    g = lambda lo, hi: v.reindex(t + hi).values - v.reindex(t + lo).values
    return nat.assign(past3=g(-6, -3), past12=g(-15, -3), future3=g(0, 3)).dropna()


def forecast(d, cols, first):
    err = []
    for day, q in d[d.index >= first].iterrows():
        tr = d[d.index < day - pd.DateOffset(months=7)]
        b = np.linalg.lstsq(np.c_[np.ones(len(tr)), tr[cols]], tr["future3"], rcond=None)[0]
        err.append(q["future3"] - b @ np.r_[1, q[cols]])
    return np.array(err)


def hac(y, x, lags=5):
    return sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="data/beige_book/beige_book_reports.parquet")
    ap.add_argument("--out", default="data/beige_book")
    ap.add_argument("--results", default="results/beige_book")
    ap.add_argument("--state-map", default="src/c_text/state_to_district_draft.csv")
    ap.add_argument("--test-start", default="2016-01-01")
    a = ap.parse_args()
    llm = pd.read_parquet(os.path.join(a.out, "scores_main.parquet"))
    llm["release_date"] = pd.to_datetime(llm["release_date"])
    rep = pd.read_parquet(a.reports)[["issue", "district_num", "text"]]
    d = llm[["issue", "release_date", "district_num"]].merge(rep, on=["issue", "district_num"], validate="one_to_one")
    wc = pd.concat([d.drop(columns="text"), pd.DataFrame([score_text(x) for x in d["text"]])], axis=1)
    wc.to_parquet(os.path.join(a.out, "scores_word_count.parquet"), index=False)

    m = llm.merge(wc, on=["issue", "district_num"], suffixes=("", "_wc"))
    out = {"reports": len(m), "report_level_spearman": {}, "fred": {}, "house_prices_3m_ahead": {}}
    for t in TOPICS:
        out["report_level_spearman"][t] = V.spearman(m[t].values.astype(float), m[f"{t}_wc"].values.astype(float))
    fl, fw = fred_check(llm, a), fred_check(wc, a)
    for k in fl["national"]:
        out["fred"][f"national {k}"] = {"llm": fl["national"][k]["rho"], "word_count": fw["national"][k]["rho"],
                                        "expected_sign": fl["national"][k]["expected_sign"]}
    for k in fl["district"]:
        for lvl in ("pooled", "within_issue"):
            out["fred"][f"district {lvl} {k}"] = {"llm": fl["district"][k][lvl]["rho"],
                                                  "word_count": fw["district"][k][lvl]["rho"],
                                                  "expected_sign": fl["district"][k]["expected_sign"]}

    nat = pd.DataFrame({"llm": llm.groupby("release_date")["housing"].mean(),
                        "word_count": wc.groupby("release_date")["housing"].mean()})
    nat = (nat - nat[nat.index < a.test_start].mean()) / nat[nat.index < a.test_start].std()
    h = house_prices(nat, os.path.join(a.out, "fred_cache"))
    base = ["past3", "past12"]
    sets = {"past prices": base, "+ word count": base + ["word_count"], "+ LLM": base + ["llm"],
            "+ both": base + ["word_count", "llm"]}
    errs = {k: forecast(h, c, a.test_start) for k, c in sets.items()}
    for k, c in sets.items():
        f = hac(h["future3"], sm.add_constant(h[c]))
        out["house_prices_3m_ahead"][k] = {
            "r2_all_years": f.rsquared, "t": {x: f.tvalues[x] for x in c if x not in base},
            "rmse_test": float(np.sqrt((errs[k] ** 2).mean())), "n": len(h), "n_test": len(errs[k])}
    gap = errs["+ word count"] ** 2 - errs["+ LLM"] ** 2
    out["llm_vs_word_count_dm_t"] = float(hac(gap, np.ones(len(gap))).tvalues[0])
    with open(os.path.join(a.results, "word_count.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
