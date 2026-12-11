import argparse
import glob
import html
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("score_llm", os.path.join(HERE, "02_score_llm.py"))
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)
TOPICS = S.TOPICS
LABELS = [-2, -1, 0, 1, 2]


def era_of(year):
    return pd.cut(year, [1997, 2006, 2010, 2016, 2019, 2026], labels=["1998-06", "2007-10", "2011-16", "2017-19", "2020-26"])


def cmd_sample(a, d):
    vdir = os.path.join(a.out, "validation")
    os.makedirs(vdir, exist_ok=True)
    spath = os.path.join(vdir, "sample.csv")
    if os.path.exists(spath) and not a.force:
        sys.exit(f"{spath} exists (hand scores may refer to it). Use --force to draw a new sample.")
    pilot = set(S.pilot_sample(d, 20).index)
    pool = d[~d.index.isin(pilot)].assign(era=lambda x: era_of(x["release_date"].dt.year))
    per = a.n // pool["era"].nunique()
    rng = np.random.default_rng(a.seed)
    picks = []
    for _, g in pool.groupby("era", observed=True):
        g = g.sample(frac=1, random_state=int(rng.integers(1 << 31)))
        g = g.assign(r=g.groupby("district_num").cumcount()).sort_values(["r", "district_num"])
        picks.append(g.head(per))
    smp = pd.concat(picks).sample(frac=1, random_state=a.seed)
    scorers = [s.strip() for s in a.scorers.split(",") if s.strip()]
    ov = min(a.overlap if len(scorers) > 1 else 0, len(smp))
    assign = [scorers] * ov + [[scorers[i % len(scorers)]] for i in range(len(smp) - ov)]
    smp = smp.assign(scorers=["|".join(x) for x in assign])
    smp[["key", "issue", "district_code", "era", "scorers"]].to_csv(spath, index=False)
    with open(os.path.join(vdir, "sample_keys.txt"), "w") as f:
        f.write("\n".join(smp["key"]) + "\n")
    for sc in scorers:
        mine = smp[smp["scorers"].str.split("|").apply(lambda x: sc in x)]
        page = scoring_page(sc, [{"key": k, "text": t} for k, t in zip(mine["key"], mine["text"])], a.seed)
        with open(os.path.join(vdir, f"hand_scoring_{sc}.html"), "w") as f:
            f.write(page)
        print(f"scorer {sc}: {len(mine)} reports -> {vdir}/hand_scoring_{sc}.html")
    print(f"{len(smp)} reports ({ov} scored by everyone) | by era: {smp['era'].value_counts().sort_index().to_dict()} | "
          f"districts: {smp['district_code'].nunique()}")


def scoring_page(scorer, reports, sample_id) -> str:
    guide = html.escape(S.SYSTEM_PROMPT.split("Rules:")[0].strip()).replace("\n", "<br>")
    data = json.dumps({"scorer": scorer, "sample": sample_id, "reports": reports}).replace("</", "<\\/")
    return PAGE.replace("__SCORER__", html.escape(scorer)).replace("__GUIDE__", guide).replace("__DATA__", data)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Beige Book hand scoring</title>
<style>
:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6a66;--line:#dedbd3;--card:#fff;--accent:#2f5d8a;--sel:#2f5d8a;--selfg:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#1b1b1a;--fg:#ecebe7;--muted:#a3a19b;--line:#3a3936;--card:#242422;--accent:#8db4dc;--sel:#8db4dc;--selfg:#111}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,-apple-system,sans-serif}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:10px;align-items:center;flex-wrap:wrap;z-index:2}
header b{margin-right:auto}button{font:inherit;padding:6px 12px;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:6px;cursor:pointer}
button.on{background:var(--sel);color:var(--selfg);border-color:var(--sel)}main{max-width:860px;margin:0 auto;padding:16px}
details{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px;margin-bottom:14px}
.text{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:16px 18px;white-space:pre-wrap;max-height:55vh;overflow:auto}
.topic{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:10px 0}.topic span{width:72px;font-weight:600}
.nav{display:flex;gap:8px;align-items:center;margin-top:14px;flex-wrap:wrap}.muted{color:var(--muted);font-size:14px}
textarea{width:100%;font:inherit;padding:6px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg)}
</style></head><body>
<header><b>Scorer __SCORER__ · <span id="prog"></span></b>
<button id="dl">Download CSV</button><label><button onclick="document.getElementById('up').click()">Load CSV</button>
<input id="up" type="file" accept=".csv" hidden></label></header>
<main>
<details><summary>Scoring guide (same as the model's instructions)</summary><p>__GUIDE__</p>
<p>Use only what the report says. Pick <i>not discussed</i> if the report says nothing about the topic.
The date and district are hidden on purpose.</p></details>
<p id="warn" hidden style="color:#b3261e">This browser is not saving answers. Download the CSV before you close the page,
and use Load CSV to continue later.</p>
<div class="muted" id="where"></div><div class="text" id="text"></div>
<div id="topics"></div>
<textarea id="note" rows="2" placeholder="Optional note"></textarea>
<div class="nav"><button id="prev">← Previous</button><button id="next">Next →</button>
<button id="nextopen">Next unscored</button><span class="muted">Answers save in this browser as you go. Download the CSV when done.</span></div>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent), R=D.reports, T=['housing','labor','credit'];
const KEY='bb_hand_'+D.scorer+'_'+D.sample; let ans={}, i=0, dirty=false, stored=true;
try{ans=JSON.parse(localStorage.getItem(KEY)||'{}');localStorage.setItem(KEY+'_t','1')}catch(e){stored=false}
document.getElementById('warn').hidden=stored;
const save=()=>{dirty=true;try{localStorage.setItem(KEY,JSON.stringify(ans))}catch(e){}};
window.addEventListener('beforeunload',e=>{if(dirty&&!stored){e.preventDefault();e.returnValue=''}});
const done=k=>ans[k]&&T.every(t=>ans[k][t]!==undefined);
function show(){const r=R[i],a=ans[r.key]||{};
 document.getElementById('where').textContent='Report '+(i+1)+' of '+R.length+(done(r.key)?' · scored':'');
 document.getElementById('text').textContent=r.text; document.getElementById('text').scrollTop=0;
 document.getElementById('note').value=a.note||'';
 const box=document.getElementById('topics'); box.innerHTML='';
 T.forEach(t=>{const row=document.createElement('div');row.className='topic';row.innerHTML='<span>'+t+'</span>';
  ['-2','-1','0','+1','+2','not discussed'].forEach(v=>{const val=v==='not discussed'?'nd':String(parseInt(v));
   const b=document.createElement('button');b.textContent=v;if(a[t]===val)b.className='on';
   b.onclick=()=>{ans[r.key]=Object.assign(ans[r.key]||{},{[t]:val,at:new Date().toISOString()});save();show()};row.appendChild(b)});
  box.appendChild(row)});
 document.getElementById('prog').textContent=R.filter(x=>done(x.key)).length+' / '+R.length+' scored';}
document.getElementById('note').oninput=e=>{const k=R[i].key;ans[k]=Object.assign(ans[k]||{},{note:e.target.value});save()};
document.getElementById('prev').onclick=()=>{if(i>0){i--;show()}};
document.getElementById('next').onclick=()=>{if(i<R.length-1){i++;show()}};
document.getElementById('nextopen').onclick=()=>{for(let s=1;s<=R.length;s++){const j=(i+s)%R.length;if(!done(R[j].key)){i=j;show();return}}};
const q=s=>'"'+String(s??'').replace(/"/g,'""')+'"';
document.getElementById('dl').onclick=()=>{const rows=[['key','scorer','housing','labor','credit','note','scored_at'].join(',')];
 R.forEach(r=>{const a=ans[r.key]||{};rows.push([r.key,D.scorer,a.housing??'',a.labor??'',a.credit??'',q(a.note),a.at??''].join(','))});
 const u=URL.createObjectURL(new Blob([rows.join('\n')+'\n'],{type:'text/csv'}));const l=document.createElement('a');
 l.href=u;l.download='hand_scores_'+D.scorer+'.csv';l.click();URL.revokeObjectURL(u);dirty=false};
document.getElementById('up').onchange=e=>{const f=e.target.files[0];if(!f)return;f.text().then(txt=>{
 txt.trim().split('\n').slice(1).forEach(line=>{const c=line.match(/("([^"]|"")*"|[^,]*)(,|$)/g).map(x=>x.replace(/,$/,''));
  const k=c[0];if(!R.some(r=>r.key===k))return;const a={};T.forEach((t,j)=>{if(c[2+j]!=='')a[t]=c[2+j]});
  a.note=(c[5]||'').replace(/^"|"$/g,'').replace(/""/g,'"');if(c[6])a.at=c[6];ans[k]=a});save();show()})};
show();
</script></body></html>
"""


def kappa_qw(x, y):
    from sklearn.metrics import cohen_kappa_score
    if len(set(x) | set(y)) < 2:
        return float("nan")
    return float(cohen_kappa_score(x, y, labels=LABELS, weights="quadratic"))


def agreement(x, y, keys, seed=0, boot=1000):
    x, y, keys = np.asarray(x), np.asarray(y), np.asarray(keys)
    out = {"n": int(len(x)), "exact": float(np.mean(x == y)), "within_1": float(np.mean(np.abs(x - y) <= 1)),
           "kappa_qw": kappa_qw(x, y)}
    uk = np.unique(keys)
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(boot):
        pick = rng.choice(uk, len(uk))
        idx = np.concatenate([np.flatnonzero(keys == k) for k in pick])
        ks.append(kappa_qw(x[idx], y[idx]))
    lo, hi = np.nanpercentile(ks, [2.5, 97.5])
    out["kappa_ci95"] = [float(lo), float(hi)]
    return out


def code(v):
    if isinstance(v, str):
        v = v.strip()
        return (0, False) if v in ("nd", "") else (int(float(v)), True)
    return (0, False) if pd.isna(v) else (int(v), True)


def cmd_report(a, d):
    vdir = os.path.join(a.out, "validation")
    res = {"prompt_version": S.PROMPT_VERSION}
    main = pd.read_parquet(os.path.join(a.out, "scores_main.parquet"))
    main["key"] = main["issue"] + "-" + main["district_code"]
    llm = main.set_index("key")

    files = sorted(glob.glob(os.path.join(vdir, "hand_scores_*.csv")))
    if files:
        h = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files])
        h = h[(h[TOPICS] != "").all(axis=1)]
        res["hand_rows"] = int(len(h))
        res["llm_vs_hand"], res["hand_vs_hand"] = {}, {}
        for t in TOPICS:
            hx = [code(v) for v in h[t]]
            lx = [code(llm.loc[k, t]) for k in h["key"]]
            r = agreement([s for s, _ in lx], [s for s, _ in hx], h["key"].values)
            r["discussed_agree"] = float(np.mean([p[1] == q[1] for p, q in zip(lx, hx)]))
            res["llm_vs_hand"][t] = r
            pairs = []
            for k, g in h.groupby("key"):
                vals = [code(v)[0] for v in g[t]]
                pairs += [(vals[i], vals[j], k) for i in range(len(vals)) for j in range(i + 1, len(vals))]
            if pairs:
                res["hand_vs_hand"][t] = agreement(*map(list, zip(*pairs)))
    else:
        print(f"no hand_scores_*.csv in {vdir} yet: skipping the human comparison")

    rpath = os.path.join(a.out, "scores_rerun1.parquet")
    if os.path.exists(rpath):
        rr = pd.read_parquet(rpath)
        rr["key"] = rr["issue"] + "-" + rr["district_code"]
        rr = rr.set_index("key")
        both = rr.index.intersection(llm.index)
        res["stability_main_vs_rerun1"] = {t: agreement([code(llm.loc[k, t])[0] for k in both],
                                                        [code(rr.loc[k, t])[0] for k in both], both.values)
                                           for t in TOPICS}
    fpath = os.path.join(a.results, "validation_fred.json")
    if os.path.exists(fpath):
        res["fred"] = json.load(open(fpath))
    os.makedirs(a.results, exist_ok=True)
    with open(os.path.join(a.results, "validation.json"), "w") as f:
        json.dump(res, f, indent=1)
    rows = []
    for part in ("llm_vs_hand", "hand_vs_hand", "stability_main_vs_rerun1"):
        for t, r in res.get(part, {}).items():
            rows.append({"comparison": part, "topic": t, "n": r["n"], "exact": round(r["exact"], 3),
                         "within_1": round(r["within_1"], 3), "kappa_qw": round(r["kappa_qw"], 3),
                         "kappa_ci95": f"{r['kappa_ci95'][0]:.2f} to {r['kappa_ci95'][1]:.2f}"})
    if rows:
        tab = pd.DataFrame(rows)
        tab.to_csv(os.path.join(a.results, "validation_agreement.csv"), index=False)
        print(tab.to_string(index=False))
    print(f"-> {a.results}/validation.json")


NATIONAL = {
    "labor": [("UNRATE", "diff", -1), ("PAYEMS", "pct", +1)],
    "housing": [("HOUST", "pct", +1), ("CSUSHPISA", "pct", +1)],
    "credit": [("DRSFRMACBS", "diff", -1), ("DRTSCILM", "level", -1)],
}
STATE = {"labor": ("{st}UR", "diff", -1), "housing": ("{st}BPPRIVSA", "pct", +1)}


def fred(series, cache):
    path = os.path.join(cache, f"{series}.csv")
    if not os.path.exists(path):
        for attempt in range(3):
            try:
                df = pd.read_csv(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}")
                break
            except Exception as e:
                if attempt == 2:
                    raise SystemExit(f"FRED download failed for {series}: {e}")
                time.sleep(3)
        df.to_csv(path, index=False)
        time.sleep(0.4)
    df = pd.read_csv(path)
    s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    s.index = pd.to_datetime(df.iloc[:, 0])
    return s.resample("MS").mean().ffill()


def change_before(s, release, how):
    m = (release.dt.to_period("M").dt.to_timestamp()) - pd.DateOffset(months=1)
    now, before = s.reindex(m).values, s.reindex(m - pd.DateOffset(months=3)).values
    if how == "level":
        return now
    with np.errstate(divide="ignore", invalid="ignore"):
        return now - before if how == "diff" else 100 * (now / before - 1)


def spearman(x, y):
    from scipy.stats import spearmanr
    ok = ~(np.isnan(x) | np.isnan(y))
    r, p = spearmanr(x[ok], y[ok])
    return {"rho": round(float(r), 3), "p": float(p), "n": int(ok.sum())}


def cmd_fred(a, d):
    cache = os.path.join(a.out, "fred_cache")
    os.makedirs(cache, exist_ok=True)
    sc = pd.read_parquet(os.path.join(a.out, "scores_main.parquet"))
    sc["release_date"] = pd.to_datetime(sc["release_date"])
    out = {"national": {}, "district": {}}
    nat = sc.groupby("release_date")[TOPICS].mean().reset_index()
    for t, lst in NATIONAL.items():
        for series, how, sign in lst:
            x = change_before(fred(series, cache), nat["release_date"], how)
            out["national"][f"{t}~{series}_{how}"] = {**spearman(nat[t].values, np.asarray(x, float)), "expected_sign": sign}

    smap = pd.read_csv(a.state_map, comment="#")
    states = [s for s in smap["state"] if len(s) == 2 and s not in ("PR", "GU", "VI", "AS", "MP")]
    smap = smap[smap["state"].isin(states)]
    for t, (pat, how, sign) in STATE.items():
        vals = []
        for st in states:
            x = change_before(fred(pat.format(st=st), cache), sc["release_date"], how)
            vals.append(pd.DataFrame({"row": sc.index, "state": st, "x": x}))
        v = pd.concat(vals).merge(smap[["state", "district_num"]], on="state")
        v = v[v["district_num"].values == sc.loc[v["row"], "district_num"].values]
        dx = v.groupby("row")["x"].mean()
        g = sc.loc[dx.index, ["release_date", t]].assign(x=dx.values)
        pooled = spearman(g[t].values.astype(float), g["x"].values.astype(float))
        w = g.assign(**{t: g[t] - g.groupby("release_date")[t].transform("mean"),
                        "x": g["x"] - g.groupby("release_date")["x"].transform("mean")})
        within = spearman(w[t].values.astype(float), w["x"].values.astype(float))
        series = pat.format(st="<state>")
        out["district"][f"{t}~{series}_{how}"] = {"pooled": pooled, "within_issue": within, "expected_sign": sign}
    os.makedirs(a.results, exist_ok=True)
    with open(os.path.join(a.results, "validation_fred.json"), "w") as f:
        json.dump(out, f, indent=1)
    for lvl in ("national", "district"):
        for k, r in out[lvl].items():
            if lvl == "national":
                print(f"{lvl:9s} {k:28s} rho {r['rho']:+.2f} (n {r['n']}, expected {r['expected_sign']:+d})")
            else:
                print(f"{lvl:9s} {k:28s} pooled rho {r['pooled']['rho']:+.2f}, within issue {r['within_issue']['rho']:+.2f} "
                      f"(p {r['within_issue']['p']:.3f}) "
                      f"(n {r['pooled']['n']}, expected {r['expected_sign']:+d})")
    print(f"-> {a.results}/validation_fred.json")


LAGS = list(range(-12, 13, 3))


def change_ending(s, end, how):
    now, before = s.reindex(end).values, s.reindex(end - pd.DateOffset(months=3)).values
    if how == "level":
        return now
    with np.errstate(divide="ignore", invalid="ignore"):
        return now - before if how == "diff" else 100 * (now / before - 1)


def cmd_leadlag(a, d):
    cache = os.path.join(a.out, "fred_cache")
    os.makedirs(cache, exist_ok=True)
    sc = pd.read_parquet(os.path.join(a.out, "scores_main.parquet"))
    sc["release_date"] = pd.to_datetime(sc["release_date"])
    base = lambda rel: rel.dt.to_period("M").dt.to_timestamp() - pd.DateOffset(months=1)
    rows = []
    nat = sc.groupby("release_date")[TOPICS].mean().reset_index()
    for t, lst in NATIONAL.items():
        for series, how, sign in lst:
            s = fred(series, cache)
            for k in LAGS:
                x = change_ending(s, base(nat["release_date"]) + pd.DateOffset(months=k), how)
                r = spearman(nat[t].values, np.asarray(x, float))
                rows.append({"level": "national", "topic": t, "series": f"{series} {how}", "lag_months": k,
                             "rho": r["rho"], "n": r["n"], "expected_sign": sign})
    smap = pd.read_csv(a.state_map, comment="#")
    states = [x for x in smap["state"] if len(x) == 2 and x not in ("PR", "GU", "VI", "AS", "MP")]
    smap = smap[smap["state"].isin(states)].set_index("state")["district_num"]
    for t, (pat, how, sign) in STATE.items():
        series = {st: fred(pat.format(st=st), cache) for st in states}
        for k in LAGS:
            end = base(sc["release_date"]) + pd.DateOffset(months=k)
            x = pd.DataFrame({st: change_ending(series[st], end, how) for st in states}, index=sc.index)
            dist = pd.DataFrame({dn: x[smap[smap == dn].index].mean(axis=1) for dn in range(1, 13)})
            g = sc[["release_date", t]].assign(x=[dist.at[i, dn] for i, dn in zip(sc.index, sc["district_num"])])
            w = g.assign(**{t: g[t] - g.groupby("release_date")[t].transform("mean"),
                            "x": g["x"] - g.groupby("release_date")["x"].transform("mean")})
            r = spearman(w[t].values.astype(float), w["x"].values.astype(float))
            rows.append({"level": "district, within issue", "topic": t, "series": pat.format(st="state") + f" {how}",
                         "lag_months": k, "rho": r["rho"], "n": r["n"], "expected_sign": sign})
    tab = pd.DataFrame(rows)
    tab["rho_expected_dir"] = tab["rho"] * tab["expected_sign"]
    os.makedirs(a.results, exist_ok=True)
    tab.to_csv(os.path.join(a.results, "validation_leadlag.csv"), index=False)
    peak = tab.loc[tab.groupby(["level", "series"])["rho_expected_dir"].idxmax()]
    print("lag with the strongest correlation in the expected direction (> 0 months = score leads the data):")
    for _, r in peak.iterrows():
        at0 = tab[(tab.series == r.series) & (tab.level == r.level) & (tab.lag_months == 0)]["rho_expected_dir"].iloc[0]
        print(f"  {r.level:22s} {r.topic:8s} {r.series:22s} peak {r.lag_months:+3d} months, rho {r.rho_expected_dir:+.2f} "
              f"(at 0: {at0:+.2f})")
    leadlag_figure(tab, os.path.join(a.results, "leadlag.png"))
    print(f"-> {a.results}/validation_leadlag.csv, leadlag.png")


def leadlag_figure(tab, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": "#c3c2b7",
                         "axes.labelcolor": "#52514e", "xtick.color": "#898781", "ytick.color": "#898781"})
    names = {"HOUST pct": "housing starts", "CSUSHPISA pct": "Case-Shiller home prices",
             "stateBPPRIVSA pct": "state building permits", "UNRATE diff": "unemployment rate (falling)",
             "PAYEMS pct": "payroll employment", "stateUR diff": "state unemployment (falling)",
             "DRSFRMACBS diff": "mortgage delinquency (falling)", "DRTSCILM level": "banks tightening (fewer)"}
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True)
    for ax, t in zip(axes, TOPICS):
        sub = tab[tab["topic"] == t]
        for i, ((lvl, ser), g) in enumerate(sub.groupby(["level", "series"], sort=False)):
            label = names.get(ser, ser) + (" · national" if lvl == "national" else " · district gap")
            ax.plot(g["lag_months"], g["rho_expected_dir"], color=colors[i % 3], lw=2, marker="o", ms=4,
                    ls="-" if lvl == "national" else "--", label=label)
        ax.axvline(0, color="#c3c2b7", lw=1)
        ax.axhline(0, color="#c3c2b7", lw=1)
        ax.set_title(t, color="#0b0b0b", loc="left", fontsize=10)
        ax.grid(axis="y", color="#e1e0d9", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.13))
        ax.set_xticks(LAGS)
    axes[0].set_ylabel("Spearman ρ with the Beige Book score")
    fig.text(0.5, 0.97, "FRED change measured before (−) or after (+) the report, in months.  "
             "A peak right of 0 means the score moves first.", ha="center", color="#52514e", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["sample", "fred", "leadlag", "report"])
    ap.add_argument("--reports", default="data/beige_book/beige_book_reports.parquet")
    ap.add_argument("--out", default="data/beige_book")
    ap.add_argument("--results", default="results/beige_book")
    ap.add_argument("--state-map", default="src/c_text/state_to_district_draft.csv")
    ap.add_argument("--n", type=int, default=100, help="sample: reports in the validation sample")
    ap.add_argument("--overlap", type=int, default=20, help="sample: reports every scorer scores")
    ap.add_argument("--scorers", default="A,B,C", help="sample: comma-separated scorer names")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--force", action="store_true", help="sample: replace an existing sample")
    a = ap.parse_args()
    d = S.load_reports(a.reports)
    {"sample": cmd_sample, "fred": cmd_fred, "leadlag": cmd_leadlag, "report": cmd_report}[a.command](a, d)


if __name__ == "__main__":
    main()
