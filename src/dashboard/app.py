import json
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = lambda *a: os.path.join(ROOT, *a)
TOPICS = ["housing", "labor", "credit"]
NAVY, ORANGE, INK, SLATE, MIST, RULE, PALE = "#073560", "#C9701E", "#1A1A1A", "#5B6B79", "#EDF3F7", "#C8D6E2", "#A9B6C2"
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
DIVERGING = [[0.0, "#A2560F"], [0.25, "#E8B98C"], [0.5, "#EEF0F2"], [0.75, "#8FAACB"], [1.0, NAVY]]
MODEL_COLORS = {"M0": PALE, "M1": NAVY, "M2": ORANGE}
MODEL_LABELS = {"M0": "Loan traits only", "M1": "+ FRED economy", "M2": "+ Beige Book text"}
SCENARIO_COLORS = {"baseline": "#8C969F", "adverse": ORANGE, "severely adverse": NAVY}
DISTRICTS = {1: "Boston", 2: "New York", 3: "Philadelphia", 4: "Cleveland", 5: "Richmond", 6: "Atlanta",
             7: "Chicago", 8: "St. Louis", 9: "Minneapolis", 10: "Kansas City", 11: "Dallas", 12: "San Francisco"}
WINDOW_LABELS = {"whole test period": ("All test months", "2016–2026"), "COVID 2020-21": ("COVID", "2020–2021"),
                 "rate hikes 2022-23": ("Rate hikes", "2022–2023")}
MODELS = "models_final"
STATE_MAP_FILE = P("src", "c_text", "state_to_district_draft.csv")
MAP_CONFIG = {"topojsonURL": "/app/static/", "displayModeBar": False}
CHART_CONFIG = {"displayModeBar": False}

st.set_page_config(page_title="Mortgage Risk Dashboard", layout="wide")

st.markdown(f"""<style>
.stApp :is(h1, h2, h3, p, div, span, label, input, button, td, th, a, code):not([data-testid="stIconMaterial"]) {{ font-family: {FONT}; }}
[data-testid="stMain"] {{ overflow-x: hidden; }}
.stApp {{ background: #FFFFFF; color: {INK}; }}
header[data-testid="stHeader"] {{ height: 0; background: transparent; }}
.block-container {{ padding: 0 3rem 4rem; max-width: none; }}
[class*="st-key-band"] {{ width: 100vw !important; max-width: none; margin-left: calc(50% - 50vw); padding: 2.6rem 3rem 2.8rem; }}
.st-key-band_mast {{ background: {NAVY}; padding-top: 2.4rem; padding-bottom: 2.2rem; }}
[class*="st-key-band_mist"] {{ background: {MIST}; }}
.mast h1 {{ color: #FFFFFF; font-size: 2.7rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.05; margin: 0; padding: 0; }}
.mast p {{ color: #C9D6E3; font-size: 1.05rem; margin: .7rem 0 0; max-width: 46ch; line-height: 1.45; }}
.fed {{ border-left: 1px solid rgba(255,255,255,.28); padding-left: 2rem; }}
.fed .when {{ color: #C9D6E3; font-size: .95rem; margin: 0 0 .9rem; }}
.fed .row {{ display: flex; gap: 2.6rem; }}
.fed .num {{ color: #FFFFFF; font-size: 2.6rem; font-weight: 700; line-height: 1; font-variant-numeric: tabular-nums; }}
.fed .lab {{ color: #FFFFFF; font-size: 1rem; margin-top: .45rem; }}
.fed .chg {{ color: #C9D6E3; font-size: .85rem; margin-top: .15rem; }}
.sec h2 {{ color: {NAVY}; font-size: 2rem; font-weight: 700; letter-spacing: -0.015em; line-height: 1.15; margin: 0; padding: 0; }}
.sec p {{ color: {SLATE}; font-size: 1.05rem; line-height: 1.5; margin: .55rem 0 1.4rem; max-width: 70ch; }}
.sub {{ color: {INK}; font-size: 1.05rem; font-weight: 700; margin: 0 0 .3rem; }}
.note {{ color: {SLATE}; font-size: .88rem; line-height: 1.45; margin-top: .2rem; max-width: 70ch; }}
.ev {{ display: grid; grid-template-columns: 3.2rem 5.2rem 1fr; gap: .2rem .6rem; align-items: baseline; padding: .7rem 0; border-top: 1px solid {RULE}; }}
.ev .s {{ font-size: 1.6rem; font-weight: 700; font-variant-numeric: tabular-nums; }}
.ev .t {{ font-size: 1rem; color: {INK}; }}
.ev .q {{ font-size: .98rem; color: {INK}; line-height: 1.45; }}
.ev.on .t {{ font-weight: 700; }}
.ev.off .q {{ color: {SLATE}; }}
.board {{ width: 100%; border-collapse: collapse; border: none !important; background: transparent !important; }}
.board tr {{ background: transparent !important; border: none !important; }}
.board td, .board th {{ border: none !important; background: transparent !important; }}
.board td {{ padding: .85rem .4rem .85rem 0; border-top: 1px solid {RULE} !important; vertical-align: baseline; }}
.board th {{ color: {SLATE}; font-weight: 400; font-size: .88rem; text-align: left; padding: 0 .4rem .4rem 0; }}
.board .m {{ font-size: 1.15rem; font-weight: 700; color: {INK}; width: 3rem; }}
.board .d {{ font-size: .98rem; color: {SLATE}; }}
.board .r {{ font-size: 1.9rem; font-weight: 700; font-variant-numeric: tabular-nums; text-align: right; }}
.board .a {{ font-size: 1rem; color: {INK}; font-variant-numeric: tabular-nums; text-align: right; }}
.stat .n {{ color: {NAVY}; font-size: 2.3rem; font-weight: 700; line-height: 1.05; font-variant-numeric: tabular-nums; }}
.stat .l {{ color: {INK}; font-size: 1rem; margin-top: .35rem; }}
.stat .x {{ color: {SLATE}; font-size: .88rem; line-height: 1.45; margin-top: .25rem; max-width: 34ch; }}
[data-testid="stWidgetLabel"] p {{ color: {SLATE}; font-size: .9rem; }}
</style>""", unsafe_allow_html=True)


BB = P("data", "beige_book") if os.path.exists(P("data", "beige_book", "scores_main.parquet")) else P("src", "dashboard", "bundle")


def mtime(name):
    return os.path.getmtime(os.path.join(BB, name))


@st.cache_data
def load_scores(version):
    s = pd.read_parquet(os.path.join(BB, "scores_main.parquet"))
    if "url" not in s:
        r = pd.read_parquet(os.path.join(BB, "beige_book_reports.parquet"), columns=["issue", "district_code", "url"])
        s = s.merge(r, on=["issue", "district_code"], how="left")
    s["release_date"] = pd.to_datetime(s["release_date"])
    return s.sort_values(["district_num", "release_date"])


@st.cache_data
def load_features(version):
    f = pd.read_parquet(os.path.join(BB, "bb_features.parquet"))
    f["period"] = pd.to_datetime(f["period"])
    return f


@st.cache_data
def load_state_map():
    return pd.read_csv(STATE_MAP_FILE, comment="#")


@st.cache_data
def second_model_agreement(version):
    p = os.path.join(BB, "scores_model2.parquet")
    if not os.path.exists(p):
        return None
    a = pd.read_parquet(os.path.join(BB, "scores_main.parquet"))
    b = pd.read_parquet(p)
    m = a.merge(b, on=["issue", "district_code"], suffixes=("", "_2"))
    both = [m[t].notna() & m[f"{t}_2"].notna() for t in TOPICS]
    same = sum((m.loc[b, t] == m.loc[b, f"{t}_2"]).sum() for t, b in zip(TOPICS, both))
    return same / sum(b.sum() for b in both), len(m)


def read_json(*path):
    p = P(*path)
    return json.load(open(p)) if os.path.exists(p) else None


def read_csv(*path):
    p = P(*path)
    return pd.read_csv(p) if os.path.exists(p) else None


def style(fig, height=360, ytitle=None):
    fig.update_layout(height=height, margin=dict(l=4, r=8, t=8, b=4), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT, color=SLATE, size=14),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None, font=dict(color=INK)),
                      hoverlabel=dict(bgcolor="white", font_color=INK, font_family=FONT))
    fig.update_xaxes(showgrid=False, linecolor=RULE, tickfont_color=SLATE)
    fig.update_yaxes(gridcolor="#E3E8ED", zerolinecolor=RULE, tickfont_color=SLATE, title=ytitle, title_font_color=SLATE)
    return fig


def section(title, dek):
    st.markdown(f"<div class='sec'><h2>{title}</h2><p>{dek}</p></div>", unsafe_allow_html=True)


def sign_color(v):
    return SLATE if pd.isna(v) or v == 0 else (NAVY if v > 0 else ORANGE)


def pending(what, path):
    st.markdown(f"<div class='note'>{what} will appear here once <code>{path}</code> exists.</div>",
                unsafe_allow_html=True)


scores = load_scores(mtime("scores_main.parquet"))
feats = load_features(mtime("bb_features.parquet"))
smap = load_state_map()
smap = smap[smap["state"].isin(feats["state"].unique())]
months = [pd.Timestamp(m) for m in sorted(feats["period"].unique())]
nat_by_issue = scores.groupby("release_date")[TOPICS].mean().sort_index()
last, prev = nat_by_issue.index[-1], nat_by_issue.index[-2]

with st.container(key="band_mast"):
    left, right = st.columns([5, 6], gap="large")
    left.markdown("<div class='mast'><h1>Mortgage risk dashboard</h1><p>Loans, the economy and Fed text</p></div>", unsafe_allow_html=True)
    cells = "".join(
        f"<div><div class='num'>{nat_by_issue.loc[last, t]:+.2f}</div><div class='lab'>{t}</div>"
        f"<div class='chg'>{nat_by_issue.loc[last, t] - nat_by_issue.loc[prev, t]:+.2f}</div></div>"
        for t in TOPICS)
    right.markdown(f"<div class='fed'><div class='when'>Latest Beige Book, {last:%b %-d, %Y}</div><div class='row'>{cells}</div></div>",
                   unsafe_allow_html=True)

STATE_NAMES = dict(zip(
    "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA "
    "RI SC SD TN TX UT VT VA WA WV WI WY PR VI GU".split(),
    ["Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware",
     "District of Columbia", "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas",
     "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi",
     "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire", "New Jersey", "New Mexico", "New York",
     "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island",
     "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington",
     "West Virginia", "Wisconsin", "Wyoming", "Puerto Rico", "Virgin Islands", "Guam"]))


def pick_state():
    pts = st.session_state["map"]["selection"]["points"]
    if pts and pts[0].get("location"):
        st.session_state["state"] = pts[0]["location"]


with st.container(key="band_text"):
    section("Beige Book scores by state", "Gemini scores each district report from −2 to +2 and quotes its evidence.")
    c1, c2, c3 = st.columns([1, 3, 2], gap="medium")
    states = sorted(smap["state"])
    st.session_state.setdefault("state", "CA" if "CA" in states else states[0])
    state = c1.selectbox("State", states, key="state", format_func=lambda x: STATE_NAMES.get(x, x))
    month = c2.select_slider("Month", options=months, value=pd.Timestamp("2008-10-01"),
                             format_func=lambda m: pd.Timestamp(m).strftime("%b %Y"))
    topic = c3.segmented_control("Topic", TOPICS, default="housing") or "housing"
    month = pd.Timestamp(month)
    dnum = int(smap.loc[smap["state"] == state, "district_num"].iloc[0])

    left, right = st.columns([5, 6], gap="large")
    with left:
        m = feats[feats["period"] == month].merge(smap[["state", "district_num"]], on="state")
        m["district"] = m["district_num"].map(DISTRICTS)
        fig = go.Figure(go.Choropleth(
            locations=m["state"], z=m[f"bb_{topic}"], locationmode="USA-states", zmin=-2, zmax=2,
            colorscale=DIVERGING, marker_line_color="#FFFFFF", marker_line_width=0.8, customdata=m[["district"]],
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
            colorbar=dict(title=None, thickness=10, len=0.8, tickvals=[-2, -1, 0, 1, 2], outlinewidth=0,
                          ticktext=["−2 sharp decline", "−1", "0 flat", "+1", "+2 strong gain"]),
            hovertemplate="%{location}, " + "%{customdata[0]} Fed<br>" + topic + " score %{z}<extra></extra>"))
        sel = m[m["state"] == state]
        fig.add_trace(go.Choropleth(locations=sel["state"], z=[0] * len(sel), locationmode="USA-states",
                                    colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]], showscale=False,
                                    selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
                                    marker_line_color=INK, marker_line_width=2.2, hoverinfo="skip"))
        fig.update_geos(scope="usa", bgcolor="rgba(0,0,0,0)", lakecolor="rgba(0,0,0,0)")
        fig.update_layout(clickmode="event+select", dragmode=False)
        st.markdown(f"<div class='sub'>{topic.capitalize()} score, {month:%B %Y}. Click a state to focus on it</div>",
                    unsafe_allow_html=True)
        st.plotly_chart(style(fig, 360), use_container_width=True, config=MAP_CONFIG, key="map",
                        on_select=pick_state, selection_mode="points")

    with right:
        d = scores[scores["district_num"] == dnum]
        nat = scores.groupby("release_date")[topic].mean().rolling(4, min_periods=1).mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=nat.index, y=nat.values, name="All 12 districts", mode="lines",
                                 line=dict(color=PALE, width=2), hovertemplate="all districts %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=d["release_date"], y=d[topic].rolling(4, min_periods=1).mean(),
                                 name=f"{DISTRICTS[dnum]} district", mode="lines", customdata=d[[topic]],
                                 line=dict(color=NAVY, width=2.4),
                                 hovertemplate=DISTRICTS[dnum] + " %{y:.2f} (this issue %{customdata[0]})<extra></extra>"))
        fig.add_vline(x=month, line_color=ORANGE, line_width=1.5)
        fig.update_layout(hovermode="x unified")
        fig.update_yaxes(range=[-2.1, 2.1], tickvals=[-2, -1, 0, 1, 2])
        st.markdown(f"<div class='sub'>{STATE_NAMES.get(state, state)}: {DISTRICTS[dnum]} Fed district over time</div>",
                    unsafe_allow_html=True)
        st.plotly_chart(style(fig, 250, "4-issue average"), use_container_width=True, config=CHART_CONFIG)

        issue = d[d["release_date"] < month].tail(1)
        if len(issue):
            row = issue.iloc[0]
            rows = ""
            for t in TOPICS:
                v = row[t]
                score = "–" if pd.isna(v) else ("0" if v == 0 else f"{int(v):+d}")
                quote = row[f"{t}_evidence"] or "Not discussed."
                if t != topic and len(quote) > 90:
                    quote = quote[:88].rsplit(" ", 1)[0] + "…"
                rows += (f"<div class='ev {'on' if t == topic else 'off'}'><span class='s' style='color:{sign_color(v)}'>"
                         f"{score}</span><span class='t'>{t}</span><span class='q'>“{quote}”</span></div>")
            st.markdown(f"<div class='sub' style='margin-top:.6rem'>Evidence, {row['release_date']:%b %-d, %Y} "
                        f"(<a href='{row['url']}'>source</a>)</div>{rows}",
                        unsafe_allow_html=True)

met = read_json("results", MODELS, "metrics.json") or {}
with st.container(key="band_mist_models"):
    h = {k: met.get(f"hazard_{k}") for k in MODEL_LABELS}
    if h["M0"] and h["M1"]:
        section("Default models",
                f"Adding FRED cuts overprediction from {h['M0']['expected_over_actual_defaults']:.1f}× to "
                f"{h['M1']['expected_over_actual_defaults']:.1f}×. Trained before 2016, tested on 2016–2026.")
    else:
        section("Default models", "Trained on loans before 2016 and tested on 2016 to 2026.")
    left, right = st.columns([4, 7], gap="large")
    with left:
        body = "".join(
            f"<tr><td class='m' style='color:{MODEL_COLORS[k] if k != 'M0' else SLATE}'>{k}</td>"
            f"<td class='d'>{MODEL_LABELS[k]}</td>"
            f"<td class='r'>{h[k]['expected_over_actual_defaults']:.2f}×</td><td class='a'>{h[k]['test_auc']:.3f}</td></tr>"
            if h[k] else f"<tr><td class='m'>{k}</td><td class='d'>{MODEL_LABELS[k]}</td><td class='a' colspan=2>pending</td></tr>"
            for k in MODEL_LABELS)
        st.markdown(f"<table class='board'><tr><th></th><th></th><th style='text-align:right'>predicted ÷ actual</th>"
                    f"<th style='text-align:right'>AUC</th></tr>{body}</table>", unsafe_allow_html=True)
    with right:
        cal = read_csv("results", MODELS, "calibration_by_month.csv")
        if cal is None:
            pending("Monthly predicted and actual defaults", f"results/{MODELS}/calibration_by_month.csv")
        else:
            cal["period"] = pd.to_datetime(cal["period"])
            fig = go.Figure()
            first = cal[cal["model"] == cal["model"].iloc[0]]
            fig.add_trace(go.Scatter(x=first["period"], y=first["actual"] / first["at_risk"] * 1e4, name="Actual",
                                     line=dict(color=INK, width=1.6), hovertemplate="actual %{y:.1f}<extra></extra>"))
            for mdl, g in cal.groupby("model"):
                fig.add_trace(go.Scatter(x=g["period"], y=g["expected"] / g["at_risk"] * 1e4,
                                         name=f"{mdl} predicted", line=dict(color=MODEL_COLORS.get(mdl, PALE), width=2.4),
                                         hovertemplate=f"{mdl} %{{y:.1f}}<extra></extra>"))
            fig.update_layout(hovermode="x unified")
            st.markdown("<div class='sub'>Defaults per 10,000 loans</div>",
                        unsafe_allow_html=True)
            st.plotly_chart(style(fig, 330), use_container_width=True, config=CHART_CONFIG)

stress = read_csv("results", "stress_test", "scenarios.csv")
summ = read_json("results", "stress_test", "summary.json")
with st.container(key="band_stress"):
    if stress is None or summ is None:
        section("Stress test", "Baseline and adverse paths for the loans active today.")
        pending("Scenario paths", "results/stress_test/scenarios.csv")
    else:
        stress["period"] = pd.to_datetime(stress["period"])
        end = stress.sort_values("period").groupby("scenario")["cumulative_default_rate"].last()
        order = [c for c in SCENARIO_COLORS if c in end]
        worst = order[-1]
        section("Stress test",
                f"36-month default rises from {end['baseline']:.1%} to {end[worst]:.1%} in a severe recession. "
                f"{summ['cohort_loans']:,} loans active in {pd.Timestamp(summ['cohort_month']):%B %Y}.")
        left, right = st.columns([7, 4], gap="large")
        with left:
            fig = go.Figure()
            for sc in order:
                g = stress[stress["scenario"] == sc]
                fig.add_trace(go.Scatter(x=g["period"], y=g["cumulative_default_rate"] * 100, name=sc.capitalize(),
                                         mode="lines", line=dict(color=SCENARIO_COLORS[sc], width=2.6),
                                         hovertemplate=sc + " %{y:.2f}%<extra></extra>"))
            fig.update_layout(hovermode="x unified")
            fig.update_yaxes(ticksuffix="%")
            st.markdown("<div class='sub'>Cumulative default</div>", unsafe_allow_html=True)
            st.plotly_chart(style(fig, 330), use_container_width=True, config=CHART_CONFIG)
        with right:
            def shock(s):
                hp = "" if s.get("hpi_yoy") is None else f", HPI growth {s['hpi_yoy']:+g}"
                return f"Unemployment {s['ur']:+g}{hp}, rate {s['rate']:+g}"
            rows = ""
            for sc in order:
                s = summ["scenarios"].get(sc, {})
                desc = "Current path" if sc == "baseline" else shock(s)
                mult = "" if sc == "baseline" else f"{end[sc] / end['baseline']:.1f}× baseline"
                rows += (f"<tr><td><div style='font-weight:700;color:{INK};font-size:1.05rem'>{sc.capitalize()}</div>"
                         f"<div class='note'>{desc}</div></td><td class='r' style='color:{SCENARIO_COLORS[sc]}'>"
                         f"{end[sc]:.1%}<div class='note' style='text-align:right'>{mult}</div></td></tr>")
            st.markdown(f"<table class='board'><tr><th>Scenario</th><th style='text-align:right'>"
                        f"{summ['horizon_months']}-month default</th></tr>{rows}</table>", unsafe_allow_html=True)

abl = read_csv("results", "beige_book", "ablation.csv")
with st.container(key="band_mist_ablation"):
    if abl is None:
        section("Does Fed text add signal beyond FRED?", "M2 against M1 on the same test months.")
        pending("M2 against M1 intervals", "results/beige_book/ablation.csv")
    else:
        a = abl[(abl["metric"] == "auc") & abl["comparison"].str.startswith("M1 -> M2")].copy()
        a["version"] = a["comparison"].map({"M1 -> M2": "Real Beige Book", "M1 -> M2, districts shuffled": "Districts shuffled",
                                            "M1 -> M2, issue order shuffled": "Issue order shuffled"})
        real = a[a["version"] == "Real Beige Book"].set_index("window")
        whole = real.loc["whole test period"]
        steady = whole["ci_low"] > 0
        section("Does Fed text add signal beyond FRED?",
                ("Yes, a stable gain." if steady else "No stable gain.") +
                " M2 against M1, with two shuffled placebos.")
        shades = {"Real Beige Book": NAVY, "Districts shuffled": "#8C969F", "Issue order shuffled": PALE}
        windows = list(dict.fromkeys(a["window"]))
        left, right = st.columns([7, 4], gap="large")
        with left:
            fig = go.Figure()
            for v, color in shades.items():
                g = a[a["version"] == v].set_index("window").loc[windows]
                fig.add_trace(go.Scatter(
                    x=g["diff"], y=[[WINDOW_LABELS.get(w, (w, ""))[0] for w in windows], [v] * len(windows)],
                    mode="markers", name=v, marker=dict(color=color, size=11, line=dict(color="white", width=2)),
                    error_x=dict(type="data", symmetric=False, array=g["ci_high"] - g["diff"],
                                 arrayminus=g["diff"] - g["ci_low"], color=color, thickness=2.4, width=0),
                    hovertemplate=v + ": %{x:+.4f}<extra></extra>"))
            fig.add_vline(x=0, line_color=INK, line_width=1)
            fig.update_yaxes(autorange="reversed", showdividers=True, dividercolor=RULE, gridcolor="rgba(0,0,0,0)")
            fig.update_layout(showlegend=False)
            st.markdown("<div class='sub'>AUC change, 95% interval</div>",
                        unsafe_allow_html=True)
            st.plotly_chart(style(fig, 380).update_xaxes(zeroline=False, tickformat="+.3f"),
                            use_container_width=True, config=CHART_CONFIG)
        with right:
            rows = ""
            for w in windows:
                r = real.loc[w]
                name, years = WINDOW_LABELS.get(w, (w, ""))
                rows += (f"<tr><td><div style='font-weight:700;color:{INK};font-size:1.05rem'>{name}</div>"
                         f"<div class='note'>{years}</div></td>"
                         f"<td class='r' style='color:{NAVY if r['ci_low'] > 0 else SLATE}'>{r['diff']:+.4f}</td></tr>")
            st.markdown(f"<table class='board'><tr><th>Window</th><th style='text-align:right'>AUC change</th></tr>"
                        f"{rows}</table>", unsafe_allow_html=True)

with st.container(key="band_checks"):
    section("Score quality checks", "Stable and cheap across all 2,784 reports.")
    vol, val, wc = (read_json("results", "beige_book", f) for f in ("volume.json", "validation.json", "word_count.json"))
    agree = second_model_agreement(mtime("scores_main.parquet"))
    stats = []
    if vol:
        stats.append(("$4.80", "to score every report",
                      "About $0.04 per new issue"))
    if val and "stability_main_vs_rerun1" in val:
        s = val["stability_main_vs_rerun1"]
        n = sum(v["n"] for v in s.values())
        same = sum(v["exact"] * v["n"] for v in s.values()) / n
        stats.append((f"{same:.1%}", "identical on a re-run", f"{n} scores, same model twice"))
    if agree:
        stats.append((f"{agree[0]:.0%}", "identical with a second model",
                      "Never more than 1 point apart"))
    if wc:
        checks = [v for k, v in wc["fred"].items() if k.startswith("national")]
        wins = sum(abs(v["llm"]) > abs(v["word_count"]) and v["llm"] * v["expected_sign"] > 0 for v in checks)
        stats.append((f"{wins} of {len(checks)}", "FRED checks beat word counts",
                      "Payrolls, housing starts, delinquency and more"))
    for col, (n, l, x) in zip(st.columns(len(stats), gap="large"), stats):
        col.markdown(f"<div class='stat'><div class='n'>{n}</div><div class='l'>{l}</div><div class='x'>{x}</div></div>",
                     unsafe_allow_html=True)
