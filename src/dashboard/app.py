import json
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = lambda *a: os.path.join(ROOT, *a)
TOPICS = ["housing", "labor", "credit"]
SERIES = {"housing": "#2a78d6", "labor": "#eb6834", "credit": "#1baf7a"}
MODEL_COLORS = {"M0": "#2a78d6", "M1": "#eb6834", "M2": "#1baf7a"}
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
DIVERGING = [[0.0, "#c43d3c"], [0.25, "#f0a3a2"], [0.5, "#f0efec"], [0.75, "#86b6ef"], [1.0, "#256abf"]]
DISTRICTS = {1: "Boston", 2: "New York", 3: "Philadelphia", 4: "Cleveland", 5: "Richmond", 6: "Atlanta",
             7: "Chicago", 8: "St. Louis", 9: "Minneapolis", 10: "Kansas City", 11: "Dallas", 12: "San Francisco"}
MODELS = "models_final"
SCENARIO_COLORS = {"baseline": "#898781", "adverse": "#eb6834", "severely adverse": "#a8401b"}
STATE_MAP_FILE = P("src", "c_text", "state_to_district_draft.csv")

st.set_page_config(page_title="Mortgage Risk Dashboard", layout="wide")


def mtime(*path):
    return os.path.getmtime(P(*path))


@st.cache_data
def load_scores(version):
    s = pd.read_parquet(P("data", "beige_book", "scores_main.parquet"))
    r = pd.read_parquet(P("data", "beige_book", "beige_book_reports.parquet"), columns=["issue", "district_code", "url"])
    s = s.merge(r, on=["issue", "district_code"], how="left")
    s["release_date"] = pd.to_datetime(s["release_date"])
    return s.sort_values(["district_num", "release_date"])


@st.cache_data
def load_features(version):
    f = pd.read_parquet(P("data", "beige_book", "bb_features.parquet"))
    f["period"] = pd.to_datetime(f["period"])
    return f


@st.cache_data
def load_state_map():
    return pd.read_csv(STATE_MAP_FILE, comment="#")


def read_json(*path):
    p = P(*path)
    return json.load(open(p)) if os.path.exists(p) else None


def read_csv(*path):
    p = P(*path)
    return pd.read_csv(p) if os.path.exists(p) else None


def style(fig, height=360, ytitle=None):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="#fcfcfb", font=dict(family="system-ui, -apple-system, sans-serif", color=INK2),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None),
                      hoverlabel=dict(bgcolor="white", font_color=INK))
    fig.update_xaxes(showgrid=False, linecolor=AXIS, tickfont_color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=AXIS, tickfont_color=MUTED, title=ytitle, title_font_color=MUTED)
    return fig


def waiting(what, owner, contract):
    st.info(f"**Waiting for {what}** ({owner}).  \nExpected file: `{contract}`", icon="⏳")


scores = load_scores(mtime("data", "beige_book", "scores_main.parquet"))
feats = load_features(mtime("data", "beige_book", "bb_features.parquet"))
smap = load_state_map()
smap = smap[smap["state"].isin(feats["state"].unique())]
months = [pd.Timestamp(m) for m in sorted(feats["period"].unique())]

st.title("Mortgage Risk Dashboard")
st.caption("Freddie Mac loans · FRED macro data · Fed Beige Book scored by an LLM (gemini-3.8-flash)")

nat_by_issue = scores.groupby("release_date")[TOPICS].mean().sort_index()
last, prev = nat_by_issue.index[-1], nat_by_issue.index[-2]
cols = st.columns([2, 1, 1, 1])
cols[0].markdown(f"**Latest Beige Book**  \nreleased {last:%b %d, %Y}  \n"
                 f"<span style='color:{MUTED}'>12-district average, change since {prev:%b %d}</span>",
                 unsafe_allow_html=True)
for col, t in zip(cols[1:], TOPICS):
    col.metric(t, f"{nat_by_issue.loc[last, t]:+.2f}", f"{nat_by_issue.loc[last, t] - nat_by_issue.loc[prev, t]:+.2f}")

c1, c2, c3 = st.columns([1, 3, 2])
states = sorted(smap["state"])
state = c1.selectbox("State", states, index=states.index("CA") if "CA" in states else 0)
month = c2.select_slider("Month", options=months, value=pd.Timestamp("2008-10-01"),
                         format_func=lambda m: pd.Timestamp(m).strftime("%b %Y"))
topic = c3.segmented_control("Beige Book topic", TOPICS, default="housing") or "housing"
month = pd.Timestamp(month)
dnum = int(smap.loc[smap["state"] == state, "district_num"].iloc[0])

left, right = st.columns([5, 6], gap="large")

with left:
    st.subheader("By state")
    risk = read_csv("results", MODELS, "state_risk.csv")
    mode = st.segmented_control("Color states by", ["Beige Book score", "Predicted default risk"],
                                default="Beige Book score", key="mapmode") or "Beige Book score"
    if mode == "Predicted default risk" and risk is None:
        waiting("state-level predicted default risk", "Member A", f"results/{MODELS}/state_risk.csv")
    elif mode == "Predicted default risk":
        risk["period"] = pd.to_datetime(risk["period"])
        m = risk[risk["period"] == month]
        fig = go.Figure(go.Choropleth(locations=m["state"], z=m["predicted_pd"] * 1e4, locationmode="USA-states",
                                      colorscale=[[0, "#cde2fb"], [1, "#104281"]], marker_line_color=AXIS,
                                      colorbar=dict(title="bp / month", thickness=10),
                                      hovertemplate="%{location}: %{z:.1f} bp<extra></extra>"))
        fig.update_geos(scope="usa", bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(style(fig, 330), use_container_width=True, config={"topojsonURL": "/app/static/"})
    else:
        m = feats[feats["period"] == month].merge(smap[["state", "district_num"]], on="state")
        m["district"] = m["district_num"].map(DISTRICTS)
        z = m[f"bb_{topic}"]
        fig = go.Figure(go.Choropleth(
            locations=m["state"], z=z, locationmode="USA-states", zmin=-2, zmax=2, colorscale=DIVERGING,
            marker_line_color=AXIS, marker_line_width=0.8, customdata=m[["district"]],
            colorbar=dict(title=None, thickness=10, tickvals=[-2, -1, 0, 1, 2],
                          ticktext=["−2 sharp decline", "−1", "0 flat", "+1", "+2 strong gain"]),
            hovertemplate="%{location} · %{customdata[0]} Fed<br>" + topic + " score %{z}<extra></extra>"))
        fig.update_geos(scope="usa", bgcolor="rgba(0,0,0,0)", lakecolor="rgba(0,0,0,0)")
        st.plotly_chart(style(fig, 330), use_container_width=True, config={"topojsonURL": "/app/static/"})
        st.caption(f"{topic.capitalize()} score from the latest Beige Book released before "
                   f"{month:%b %Y}. Gray = flat or not discussed. States take their Fed district's score.")

with right:
    st.subheader(f"Beige Book · {DISTRICTS[dnum]} Fed district")
    d = scores[scores["district_num"] == dnum]
    nat = scores.groupby("release_date")[topic].mean().rolling(4, min_periods=1).mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=nat.index, y=nat.values, name="all 12 districts", mode="lines",
                             line=dict(color=MUTED, width=2), hovertemplate="all districts %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=d["release_date"], y=d[topic].rolling(4, min_periods=1).mean(),
                             name=f"{DISTRICTS[dnum]} district", mode="lines", customdata=d[[topic]],
                             line=dict(color=SERIES[topic], width=2),
                             hovertemplate=DISTRICTS[dnum] + " %{y:.2f} (this issue %{customdata[0]})<extra></extra>"))
    fig.add_vline(x=month, line_color=INK2, line_width=1, line_dash="dot")
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(range=[-2.1, 2.1], tickvals=[-2, -1, 0, 1, 2])
    st.plotly_chart(style(fig, 300, f"{topic} score, 4-issue average"), use_container_width=True)

    issue = d[d["release_date"] < month].tail(1)
    if len(issue):
        row = issue.iloc[0]
        st.markdown(f"**Evidence · report released {row['release_date']:%b %d, %Y}** "
                    f"([source]({row['url']}))")
        for t in TOPICS:
            v = row[t]
            score = "not discussed" if pd.isna(v) else f"{int(v):+d}"
            quote = row[f"{t}_evidence"] or "—"
            st.markdown(f"<div style='margin:2px 0 8px'><span style='display:inline-block;width:10px;height:10px;"
                        f"border-radius:2px;background:{SERIES[t]};margin-right:6px'></span><b>{t} {score}</b>"
                        f"<span style='color:{INK2}'> · “{quote}”</span></div>", unsafe_allow_html=True)

st.divider()

left, right = st.columns([6, 5], gap="large")

with left:
    st.subheader("Model scoreboard (test period 2016 onward)")
    met = read_json("results", MODELS, "metrics.json") or {}
    rows = []
    for name, label in [("M0", "loan traits"), ("M1", "+ FRED macro"), ("M2", "+ Beige Book")]:
        h = met.get(f"hazard_{name}")
        rows.append({"model": f"{name} ({label})",
                     "AUC": f"{h['test_auc']:.3f}" if h else "pending",
                     "KS": f"{h['test_ks']:.3f}" if h else "pending",
                     "predicted / actual defaults": f"{h['expected_over_actual_defaults']:.2f}×" if h else "pending"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    cal = read_csv("results", MODELS, "calibration_by_month.csv")
    if cal is not None:
        cal["period"] = pd.to_datetime(cal["period"])
        fig = go.Figure()
        first = cal[cal["model"] == cal["model"].iloc[0]]
        fig.add_trace(go.Scatter(x=first["period"], y=first["actual"] / first["at_risk"] * 1e4, name="actual",
                                 line=dict(color=INK, width=2), hovertemplate="actual %{y:.1f} bp<extra></extra>"))
        for mdl, g in cal.groupby("model"):
            fig.add_trace(go.Scatter(x=g["period"], y=g["expected"] / g["at_risk"] * 1e4, name=f"{mdl} predicted",
                                     line=dict(color=MODEL_COLORS.get(mdl, MUTED), width=2),
                                     hovertemplate=f"{mdl} %{{y:.1f}} bp<extra></extra>"))
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(style(fig, 260, "monthly default rate, bp"), use_container_width=True)
        missing = [m for m in ("M1", "M2") if m not in set(cal["model"])]
        if missing:
            st.caption(f"{' and '.join(missing)} appear here once Member A runs them with the macro and Beige Book features.")
    else:
        waiting("model results", "Member A", f"results/{MODELS}/metrics.json")

with right:
    st.subheader("Stress test")
    stress = read_csv("results", "stress_test", "scenarios.csv")
    if stress is None:
        waiting("baseline and adverse scenario paths", "Member B",
                "results/stress_test/scenarios.csv  (scenario, period, cumulative_default_rate)")
    else:
        stress["period"] = pd.to_datetime(stress["period"])
        fig = go.Figure()
        for sc in [c for c in SCENARIO_COLORS if c in set(stress["scenario"])]:
            g = stress[stress["scenario"] == sc]
            fig.add_trace(go.Scatter(x=g["period"], y=g["cumulative_default_rate"] * 100, name=sc, mode="lines",
                                     line=dict(color=SCENARIO_COLORS[sc], width=2),
                                     hovertemplate=sc + " %{y:.2f}%<extra></extra>"))
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(style(fig, 260, "cumulative default rate, %"), use_container_width=True)
        summ = read_json("results", "stress_test", "summary.json")
        if summ:
            end = stress.sort_values("period").groupby("scenario")["cumulative_default_rate"].last()
            cols = st.columns(len(end))
            for col, sc in zip(cols, [c for c in SCENARIO_COLORS if c in end]):
                col.metric(sc, f"{end[sc]:.1%}")
            st.caption(f"Loans active in {summ['cohort_month'][:7]}, {summ['horizon_months']} months ahead, weighted by "
                       "balance. Default and prepayment are competing exits.")

st.divider()
st.subheader("Does Fed text add signal beyond FRED?")
abl = read_csv("results", "beige_book", "ablation.csv")
if abl is None:
    waiting("M2 vs M1 confidence intervals", "Member C", "results/beige_book/ablation.csv")
else:
    a = abl[(abl["metric"] == "auc") & abl["comparison"].str.startswith("M1 -> M2")].copy()
    a["version"] = a["comparison"].map({"M1 -> M2": "real Beige Book", "M1 -> M2, districts shuffled": "districts shuffled",
                                        "M1 -> M2, issue order shuffled": "issue order shuffled"})
    shades = {"real Beige Book": SERIES["housing"], "districts shuffled": MUTED, "issue order shuffled": AXIS}
    windows = list(dict.fromkeys(a["window"]))
    left, right = st.columns([7, 4], gap="large")
    with left:
        fig = go.Figure()
        for k, (v, color) in enumerate(shades.items()):
            g = a[a["version"] == v].set_index("window").loc[windows]
            fig.add_trace(go.Scatter(
                x=g["diff"], y=[[w for w in windows], [v] * len(windows)], mode="markers", name=v,
                marker=dict(color=color, size=9, line=dict(color="white", width=2)),
                error_x=dict(type="data", symmetric=False, array=g["ci_high"] - g["diff"],
                             arrayminus=g["diff"] - g["ci_low"], color=color, thickness=2, width=0),
                hovertemplate=v + ": %{x:+.4f}<extra></extra>"))
        fig.add_vline(x=0, line_color=INK2, line_width=1)
        fig.update_yaxes(autorange="reversed", showdividers=False)
        st.plotly_chart(style(fig, 330, None).update_xaxes(title="test AUC, M2 − M1 (95% interval)",
                                                         title_font_color=MUTED, zeroline=False),
                        use_container_width=True)
    with right:
        real = a[a["version"] == "real Beige Book"].set_index("window")
        for w in windows:
            r = real.loc[w]
            st.metric(f"M2 − M1 AUC · {w}", f"{r['diff']:+.4f}", help=f"95% interval {r['ci_low']:+.4f} to {r['ci_high']:+.4f}")
        st.caption("Intervals resample test months in 6-month blocks (2,000 draws). Placebos refit M2 with the scores "
                   "shuffled across districts or across issues.")

with st.expander("Beige Book data and score checks"):
    vol, val, fred = (read_json("results", "beige_book", f) for f in ("volume.json", "validation.json", "validation_fred.json"))
    a, b, c = st.columns(3)
    if vol:
        a.metric("District reports scored", f"{vol['district_reports']:,}")
        a.caption(f"{vol['issues']} issues, {vol['first_release'][:4]}–{vol['last_release'][:4]} · "
                  f"{vol['total_words_district_reports'] / 1e6:.1f}M words")
    if val and "stability_main_vs_rerun1" in val:
        s = val["stability_main_vs_rerun1"]
        b.metric("Same score on a re-run", f"{min(v['exact'] for v in s.values()):.0%}+")
        b.caption("100 reports scored twice: " + ", ".join(f"{t} {v['exact']:.0%}" for t, v in s.items()))
    if fred:
        n = fred["national"]
        c.metric("Labor score vs payroll growth", f"ρ = {n['labor~PAYEMS_pct']['rho']:+.2f}")
        c.caption(f"Housing vs housing starts ρ = {n['housing~HOUST_pct']['rho']:+.2f} · "
                  f"credit vs bank tightening ρ = {n['credit~DRTSCILM_level']['rho']:+.2f} (national, per issue)")
    if val and "llm_vs_hand" in val:
        st.dataframe(pd.DataFrame(val["llm_vs_hand"]).T[["n", "exact", "within_1", "kappa_qw"]])
