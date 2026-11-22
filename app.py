"""
KID-WELL dashboard (Streamlit).   Run:  streamlit run app.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from kidwell import config as C
from kidwell.explain import domain_reasons
from kidwell.knowledge_base import KB_BY_ID, kb_table
from kidwell.pipeline import MODEL_NAMES, run_experiment

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "KIDWELL_Synthetic_100.csv"
ART = ROOT / "artifacts"

st.set_page_config(page_title="KID-WELL", page_icon="🌱", layout="wide")

INK, MUTED = "#1f2a37", "#6b7280"
DOM_COLOR = {"sleep": "#5b6cff", "activity": "#18a058", "nutrition": "#f0a020", "general": "#8b5cf6"}
DOM_ICON = {"sleep": "🌙", "activity": "🏃", "nutrition": "🍎", "general": "💡"}
BAND_COLOR = {"Needs attention": "#e5534b", "Moderate": "#f0a020", "On track": "#18a058", "Incomplete": "#9ca3af"}

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1320px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.kw-card {border: 1px solid rgba(128,128,128,.25); border-radius: 14px; padding: 14px 16px; margin-bottom: 12px;
          background: rgba(128,128,128,.04);}
.kw-tag {display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem; font-weight: 600; color: #fff;}
.kw-muted {color: #6b7280; font-size: .86rem;}
.kw-note {border-left: 4px solid #f0a020; padding: 8px 12px; background: rgba(240,160,32,.08); border-radius: 6px;
          font-size: .88rem; margin: 6px 0 14px 0;}
</style>""", unsafe_allow_html=True)


# ============================================================================ load / run
@st.cache_resource(show_spinner="Running the KID-WELL pipeline (audit → time series → scoring → RF + rules → evaluation)…")
def load_results(force: bool = False):
    pkl = ART / "results.pkl"
    if pkl.exists() and not force:
        try:
            with open(pkl, "rb") as fh:
                return pickle.load(fh)
        except Exception:
            pass
    return run_experiment(DATA, ART, verbose=False)


R = load_results()
pipe, scored, daily, recs = R["pipe"], R["scored"], R["daily"], R["recs"]


def tag(text, color):
    return f'<span class="kw-tag" style="background:{color}">{text}</span>'


# ============================================================================ components
def gauge(W, label):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=W, number={"suffix": " / 100", "font": {"size": 34}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": BAND_COLOR.get(label, "#888"), "thickness": 0.28},
               "steps": [{"range": [0, C.TAU_L], "color": "rgba(229,83,75,.15)"},
                         {"range": [C.TAU_L, C.TAU_H], "color": "rgba(240,160,32,.15)"},
                         {"range": [C.TAU_H, 100], "color": "rgba(24,160,88,.15)"}]}))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=20, b=0))
    return fig


def domain_bars(r):
    d = pd.DataFrame({"domain": ["Sleep", "Activity", "Nutrition", "Energy proxy*"],
                      "score": [r["S_sleep"], r["S_activity"], r["S_nutrition"], r["energy_proxy_index"]],
                      "c": [DOM_COLOR["sleep"], DOM_COLOR["activity"], DOM_COLOR["nutrition"], "#9ca3af"]})
    fig = go.Figure(go.Bar(x=d["score"], y=d["domain"], orientation="h", marker_color=d["c"],
                           text=[f"{v:.0f}" for v in d["score"]], textposition="outside"))
    fig.add_vline(C.TAU_L, line_dash="dot", line_color="#e5534b")
    fig.add_vline(C.TAU_H, line_dash="dot", line_color="#18a058")
    fig.update_layout(height=230, margin=dict(l=10, r=30, t=10, b=10), xaxis_range=[0, 110],
                      yaxis=dict(autorange="reversed"))
    return fig


def timeseries_tabs(log: pd.DataFrame, r):
    ag = r["age_group"]
    Ls, Us = C.SLEEP_TARGET[ag]
    log = log.copy()
    log["date"] = pd.to_datetime(log["date"])
    t1, t2, t3, t4 = st.tabs(["🌙 Sleep", "🏃 Activity", "📱 Screen time", "🍎 Meals & water"])
    with t1:
        fig = go.Figure()
        fig.add_hrect(Ls, Us, fillcolor="rgba(91,108,255,.12)", line_width=0, annotation_text=f"target {Ls:.0f}-{Us:.0f} h")
        fig.add_bar(x=log["date"], y=log["sleep_hours"], marker_color=np.where(log["is_weekend"], "#a5b0ff", "#5b6cff"),
                    name="sleep (h)", customdata=log[["bedtime_hour", "sleep_quality", "night_waking"]],
                    hovertemplate="%{x|%a %d %b}<br>%{y:.1f} h<br>bedtime %{customdata[0]:.2f}<br>"
                                  "quality %{customdata[1]}/5<br>woke %{customdata[2]}<extra></extra>")
        fig.add_scatter(x=log.loc[log.night_waking == 1, "date"], y=log.loc[log.night_waking == 1, "sleep_hours"] + 0.4,
                        mode="markers", marker_symbol="star", marker_color="#e5534b", name="night waking")
        fig.update_layout(height=320, margin=dict(t=30, b=10), yaxis_title="hours", legend_orientation="h")
        st.plotly_chart(fig, width="stretch")
        st.caption("Light bars = weekend nights. School-night mean feeds Eq. (2).")
    with t2:
        fig = px.bar(log, x="date", y="activity_minutes", color="activity_intensity",
                     color_discrete_map={"Light": "#9ad5b0", "Moderate": "#18a058", "Vigorous": "#0b6b39"})
        fig.add_hline(C.QUALIFYING_MINUTES, line_dash="dash", annotation_text="30-min qualifying session")
        fig.update_layout(height=320, margin=dict(t=30, b=10), yaxis_title="minutes", legend_orientation="h")
        st.plotly_chart(fig, width="stretch")
        st.caption("Days at or above the dashed line count as qualifying days (f in Eq. 3).")
    with t3:
        fig = px.line(log, x="date", y="screen_hours", markers=True)
        fig.add_hline(C.SCREEN_LIMIT[ag], line_dash="dash", line_color="#e5534b", annotation_text="guideline")
        fig.update_traces(line_color="#8b5cf6")
        fig.update_layout(height=320, margin=dict(t=30, b=10), yaxis_title="hours/day")
        st.plotly_chart(fig, width="stretch")
    with t4:
        m = log.set_index(log["date"].dt.strftime("%d %b"))[["breakfast", "lunch", "dinner", "evening_snack"]].T
        fig = px.imshow(m, color_continuous_scale=["#f3f4f6", "#f0a020"], aspect="auto", zmin=0, zmax=1)
        fig.update_layout(height=230, margin=dict(t=10, b=10), coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")
        fig = px.bar(log, x="date", y="water_glasses")
        fig.update_traces(marker_color="#3ba3d0")
        fig.update_layout(height=220, margin=dict(t=10, b=10), yaxis_title="glasses of water")
        st.plotly_chart(fig, width="stretch")


def recommendation_cards(rec):
    for i, cid in enumerate(rec["final"], 1):
        c = KB_BY_ID[cid]
        ex = rec.get("explanations", {}).get(cid, {})
        reasons = "".join(f"<li>{x}</li>" for x in ex.get("reasons", []))
        st.markdown(f"""<div class="kw-card">
            {tag(f"{DOM_ICON[c.domain]} {c.domain.title()}", DOM_COLOR[c.domain])}
            <span class="kw-muted">&nbsp;#{i} · {cid}</span>
            <div style="font-size:1.04rem; font-weight:600; margin:8px 0 4px 0">{c.text}</div>
            <div class="kw-muted"><b>Why this suggestion:</b><ul style="margin:4px 0">{reasons}</ul>
            <b>Evidence:</b> {c.evidence} &nbsp;·&nbsp; <b>Caution:</b> {c.caution}</div></div>""",
                    unsafe_allow_html=True)
        if "phi" in ex:
            with st.expander(f"SHAP contributions for {cid} (Eq. 8)"):
                phi = ex["phi"].sort_values(key=abs, ascending=False).head(10)[::-1]
                fig = go.Figure(go.Bar(x=phi.values, y=phi.index, orientation="h",
                                       marker_color=["#18a058" if v > 0 else "#e5534b" for v in phi.values]))
                fig.update_layout(height=320, margin=dict(t=10, b=10), xaxis_title="contribution to P(relevant)")
                st.plotly_chart(fig, width="stretch")
    if not rec["final"]:
        st.info("No candidate passed the rule layer for this record.")


def render_child(r, log, rec):
    lab = r["band_label"]
    c1, c2, c3 = st.columns([1.1, 1.3, 1.4])
    with c1:
        st.markdown("**Overall wellness score W** (Eq. 5)")
        st.plotly_chart(gauge(r["W"], lab), width="stretch")
        st.markdown(f"Band: {tag(lab, BAND_COLOR[lab])} <span class='kw-muted'>framework band, not a diagnosis</span>",
                    unsafe_allow_html=True)
    with c2:
        st.markdown("**Domain scores** (Eqs. 2-4)")
        st.plotly_chart(domain_bars(r), width="stretch")
        st.caption("*Energy proxy = MET-minute index from reported activity; not measured calories (Sec. V-M).")
    with c3:
        st.markdown("**What drives the scores**")
        rs = domain_reasons(r, pipe.scorer)
        for k, icon in [("sleep", "🌙"), ("activity", "🏃"), ("nutrition", "🍎"), ("screen", "📱")]:
            st.markdown(f"{icon} {rs[k]}")
        if r.get("imputed_active_days", False):
            st.caption("ℹ️ Active-days answer was ambiguous; imputed with the training median.")
    st.divider()
    left, right = st.columns([1.05, 1])
    with left:
        st.subheader("Personalised suggestions")
        st.caption("Random Forest ranks candidates → rule layer checks age, safety, relevance, repetition, diversity.")
        recommendation_cards(rec)
    with right:
        st.subheader("28-day daily log")
        timeseries_tabs(log, r)
    with st.expander("Rule-layer decision log (traceability, Sec. VI-F)"):
        st.dataframe(rec["log"], width="stretch", hide_index=True)


# ============================================================================ pages
st.sidebar.title("🌱 KID-WELL")
st.sidebar.caption("AI-driven personalised wellness recommendation framework — research prototype")
page = st.sidebar.radio("View", ["Child dashboard", "Assess a new child", "Cohort analytics",
                                 "Model evaluation", "Data audit & provenance", "Methodology"])
st.sidebar.divider()
st.sidebar.caption(f"Dataset SHA-256: `{R['audit']['sha256'][:16]}…`\n\nRF params: `{R['best_params']}`\n\n"
                   f"Pipeline runtime: {R['runtime_s']:.0f}s")
if st.sidebar.button("Re-run pipeline"):
    load_results.clear()
    (ART / "results.pkl").unlink(missing_ok=True)
    st.rerun()

NOTE = ("<div class='kw-note'>Synthetic data only. Scores summarise reported behaviour and are "
        "<b>not</b> a clinical assessment. Recommendation labels are a <b>simulated expert stand-in</b> "
        "until real expert-reviewed labels are available.</div>")

# --------------------------------------------------------------------------- child dashboard
if page == "Child dashboard":
    st.title("Child wellness dashboard")
    st.markdown(NOTE, unsafe_allow_html=True)
    s = scored.sort_values("child_id")
    opts = {f"{r.child_id} · age {int(r.age)} · {r.gender} · W={r.W:.0f} ({r.band_label}) · {r.partition}": r.child_id
            for r in s.itertuples()}
    c1, c2 = st.columns([3, 1])
    with c1:
        choice = st.selectbox("Select a child", list(opts))
    with c2:
        band_filter = st.multiselect("Filter band", list(BAND_COLOR)[:3])
    if band_filter:
        st.caption(f"{(s.band_label.isin(band_filter)).sum()} children in selected band(s)")
    cid = opts[choice]
    r = scored.set_index("child_id").loc[cid].copy(); r["child_id"] = cid
    render_child(r, daily[daily.child_id == cid], recs[cid])
    rep = pd.DataFrame([{"child_id": cid, "W": r.W, "band": r.band_label, "S_sleep": r.S_sleep,
                         "S_activity": r.S_activity, "S_nutrition": r.S_nutrition,
                         **{f"rec_{i+1}": KB_BY_ID[x].text for i, x in enumerate(recs[cid]["final"])}}])
    st.download_button("Download this child's summary (CSV)", rep.to_csv(index=False), f"{cid}_kidwell.csv")

# --------------------------------------------------------------------------- new child
elif page == "Assess a new child":
    st.title("Assess a new child")
    st.markdown("Enter the questionnaire answers. A 28-day synthetic daily log is generated from them "
                "(starting today as day one), then scored and passed through the frozen RF + rule pipeline.")
    with st.form("new"):
        a, b, c = st.columns(3)
        with a:
            st.markdown("**Profile**")
            age = st.slider("Age (years)", 3, 18, 10)
            gender = st.selectbox("Gender", ["Female", "Male"])
            area = st.selectbox("Residential area", ["Urban", "Semi - urban", "Rural"])
            diet = st.selectbox("Dietary preference", ["Vegetarian", "Non-vegetarian", "Eggetarian"])
        with b:
            st.markdown("**Sleep & screen**")
            wd = st.selectbox("School-night sleep", list(C.SLEEP_BINS), index=2)
            we = st.selectbox("Weekend sleep", list(C.SLEEP_BINS), index=4)
            wk = st.selectbox("Night waking", list(C.WAKING_BINS), index=0)
            q = st.slider("Sleep quality (1-5)", 1, 5, 4)
            scr = st.selectbox("Daily screen time", list(C.SCREEN_BINS), index=2)
        with c:
            st.markdown("**Activity & food**")
            acts = st.multiselect("Regular activities", ["Outdoor play", "Cycling", "Sports (cricket, football, badminton, etc.)",
                                                         "Dance", "Gym or fitness training", "Other"], ["Outdoor play"])
            days = st.selectbox("Active days per week", ["1", "2", "3", "4", "5", "6", "7"], index=2)
            dur = st.selectbox("Activity duration per session", list(C.DURATION_BINS), index=1)
            inten = st.selectbox("Usual intensity", ["Light (walking, slow play)", "Moderate (cycling, dancing, brisk walking)",
                                                     "Vigorous (running, competitive sports)", "Not reported"], index=1)
            meals = st.multiselect("Meals usually eaten", C.ALL_MEALS, ["Breakfast", "Lunch", "Dinner"])
            water = st.selectbox("Water glasses per day", list(C.WATER_BINS), index=4)
        go_ = st.form_submit_button("Compute KID-WELL summary", type="primary")
    if go_:
        raw = {"synthetic_record_id": "NEW_CHILD_001", "age_years": age, "gender": gender, "residential_area": area,
               "weekday_sleep_duration": wd, "weekend_sleep_duration": we, "night_waking_frequency": wk,
               "sleep_quality_1_to_5": q, "daily_screen_time": scr,
               "regular_physical_activities": ", ".join(acts) or "No regular physical activity",
               "active_days_response": days, "daily_activity_duration": dur, "dominant_activity_intensity": inten,
               "main_meals_per_day": sum(m in meals for m in C.MAIN_MEALS), "daily_meals": ", ".join(meals) or "None",
               "dietary_preference": diet, "water_glasses_per_day": water}
        base, log, s1, rec, plog = pipe.assess_new(raw, start=str(pd.Timestamp.today().date()))
        r = s1.iloc[0].copy()
        render_child(r, log, rec)

# --------------------------------------------------------------------------- cohort
elif page == "Cohort analytics":
    st.title("Cohort analytics (100 synthetic children)")
    st.markdown(NOTE, unsafe_allow_html=True)
    k = st.columns(5)
    k[0].metric("Children", len(scored))
    k[1].metric("Mean W", f"{scored.W.mean():.1f}")
    for i, b in enumerate(["Needs attention", "Moderate", "On track"]):
        k[2 + i].metric(b, int((scored.band_label == b).sum()))
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(scored, x="W", color="band_label", nbins=20, color_discrete_map=BAND_COLOR,
                           title="Distribution of overall wellness score W")
        fig.add_vline(C.TAU_L, line_dash="dot"); fig.add_vline(C.TAU_H, line_dash="dot")
        st.plotly_chart(fig, width="stretch")
    with c2:
        long = scored.melt(id_vars=["age_group"], value_vars=["S_sleep", "S_activity", "S_nutrition"],
                           var_name="domain", value_name="score")
        fig = px.box(long, x="domain", y="score", color="age_group", title="Domain scores by age group")
        st.plotly_chart(fig, width="stretch")
    c3, c4 = st.columns(2)
    with c3:
        fig = px.scatter(scored, x="sleep_weekday_mean", y="qualifying_days_per_week", color="band_label",
                         size="screen_hours_mean", hover_name="child_id", color_discrete_map=BAND_COLOR,
                         title="School-night sleep vs qualifying activity days (size = screen time)")
        st.plotly_chart(fig, width="stretch")
    with c4:
        rc = pd.Series([x for v in recs.values() for x in v["final"]]).value_counts().rename_axis("id").reset_index(name="n")
        rc["domain"] = rc["id"].map(lambda x: KB_BY_ID[x].domain)
        rc["text"] = rc["id"].map(lambda x: KB_BY_ID[x].text[:60] + "…")
        fig = px.bar(rc, x="n", y="id", color="domain", orientation="h", hover_data=["text"],
                     color_discrete_map=DOM_COLOR, title="How often each suggestion is shown")
        fig.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")
    cols = ["child_id", "partition", "age", "gender", "residential_area", "S_sleep", "S_activity", "S_nutrition",
            "W", "band_label", "energy_proxy_index", "screen_over_limit_h"]
    st.dataframe(scored[cols].sort_values("W").round(1), width="stretch", hide_index=True)
    st.download_button("Download scored cohort (CSV)", scored.to_csv(index=False), "kidwell_scored_cohort.csv")
    st.download_button("Download 28-day synthetic logs (CSV)", daily.to_csv(index=False), "kidwell_daily_logs.csv")

# --------------------------------------------------------------------------- evaluation
elif page == "Model evaluation":
    st.title("Evaluation protocol (Sec. V-S)")
    st.markdown("<div class='kw-note'>Target labels come from a <b>simulated expert</b> (KB pattern + weakest-domain "
                "priority + 10% reviewer disagreement). These numbers demonstrate the <b>evaluation code</b>; they are "
                "not evidence about real children and must be re-run with expert-reviewed labels.</div>",
                unsafe_allow_html=True)
    st.subheader("1 · Held-out test set (10 children, used once)")
    st.dataframe(R["test_summary"], width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("2 · 5-fold child-level cross-validation")
        st.dataframe(R["cv_summary"], width="stretch")
        st.subheader("3 · RF tuning on validation set")
        st.dataframe(R["tuning"].round(3), width="stretch", hide_index=True)
    with c2:
        st.subheader("4 · Pair-level classification (test)")
        pc = pd.DataFrame({k: {m: v[m] for m in ["accuracy", "precision", "recall", "macro_F1", "n_pairs"]}
                           for k, v in R["pair_cls"].items()}).T.round(3)
        st.dataframe(pc, width="stretch")
        cm = np.array(R["pair_cls"][MODEL_NAMES["rf"]]["confusion"])
        fig = px.imshow(cm, text_auto=True, x=["pred: not relevant", "pred: relevant"],
                        y=["true: not relevant", "true: relevant"], color_continuous_scale="Blues",
                        title="Random Forest confusion matrix")
        fig.update_layout(height=320, coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")
    st.subheader("5 · Explainability")
    c3, c4 = st.columns([1.4, 1])
    with c3:
        imp = R["importance"].head(15)[::-1]
        fig = px.bar(imp, x="mean_abs_SHAP", y="feature", orientation="h", title="Global importance (mean |SHAP|, test pairs)")
        fig.update_traces(marker_color="#5b6cff")
        st.plotly_chart(fig, width="stretch")
    with c4:
        st.metric("SHAP stability under 2% input noise (Spearman)", f"{R['shap_stability']:.3f}")
        sens = R["sensitivity"]
        st.metric("Weight sensitivity: median rank correlation", f"{sens.spearman_rho.median():.3f}")
        st.metric("Mean share of children changing band", f"{sens.band_change_rate.mean() * 100:.1f}%")
        fig = px.histogram(sens, x="band_change_rate", nbins=20, title="Band changes under perturbed domain weights")
        fig.update_layout(height=260)
        st.plotly_chart(fig, width="stretch")
    st.subheader("6 · Subgroup (fairness) check — out-of-fold RF")
    st.caption("Groups with n < 5 are suppressed. Differences reflect synthetic sampling, not biology.")
    st.dataframe(R["fairness"], width="stretch", hide_index=True)

# --------------------------------------------------------------------------- data audit
elif page == "Data audit & provenance":
    st.title("Data audit & provenance (Sec. IV)")
    a = R["audit"]
    k = st.columns(5)
    k[0].metric("Rows", a["n_rows"]); k[1].metric("Columns", a["n_cols"])
    k[2].metric("Duplicate IDs", a["duplicate_ids"]); k[3].metric("Contradictory activity answers", a["contradictory_activity_answers"])
    k[4].metric("Meal-count mismatches", a["meal_count_mismatch"])
    st.code(f"SHA-256: {a['sha256']}", language=None)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Unparseable 'active days' answers → missing, imputed from TRAIN median**")
        st.json(a["active_days_unparseable"])
        st.markdown(f"**Intensity 'Not reported':** {a['intensity_not_reported']}  ·  "
                    f"**Invalid category labels:** {a['invalid_category_values'] or 'none'}  ·  "
                    f"**Age out of range:** {a['age_out_of_range']}")
    with c2:
        st.markdown("**Data profile (cleaned baseline)**")
        st.dataframe(R["profile"], width="stretch")
    st.markdown("**Preprocessing log** (original file unchanged)")
    st.dataframe(R["prep_log"], width="stretch", hide_index=True)
    st.markdown("**Knowledge base of candidate recommendations**")
    st.dataframe(kb_table(), width="stretch", hide_index=True)
    st.markdown("**Dataset separation:** the DataPort synthetic file, MHMS and CMI are never joined at "
                "participant level. The 28-day logs here are generated only from the synthetic file.")

# --------------------------------------------------------------------------- methodology
else:
    st.title("Methodology as implemented")
    st.markdown("""
| Stage | Paper section | Module |
|---|---|---|
| Validate, clean, log | IV-C, V-A | `kidwell/data_audit.py` |
| Child-level 80/10/10 split, train-only imputation | V-A, V-J | `pipeline.split_children`, `KidWellPipeline.fit` |
| 28-day synthetic daily log per child | — (requested extension) | `kidwell/timeseries.py` |
| Feature engineering | V-I | `timeseries.aggregate_features` |
| Domain & overall scores, bands | V-B…E, V-K, V-L | `kidwell/scoring.py` |
| Candidate generation → RF ranking → rules | V-F, V-N, App. A | `kidwell/recommender.py`, `KidWellPipeline.recommend` |
| SHAP + plain-language reasons | V-G, V-P | `kidwell/explain.py` |
| Baselines, CV, fairness, sensitivity | V-S, V-T | `pipeline.run_experiment` |
""")
    st.latex(r"\tilde{x}_j=\min\!\Big(1,\max\!\big(0,\tfrac{x_j-L_j}{U_j-L_j}\big)\Big)\quad(1)")
    st.latex(r"S_{sleep}=100\,g(h;L_s,U_s),\; g=\max\!\big(0,1-\tfrac{\mathrm{dist}(h,[L_s,U_s])}{3\,h}\big)\quad(2)")
    st.latex(r"S_{activity}=100\min\!\big(1,\tfrac{f}{f_{ref}}\big),\; f=\text{days/wk with}\ge30\text{ min},\ f_{ref}=7\quad(3)")
    st.latex(r"S_{nutrition}=100\,(w_F F+w_B B+w_H H),\ \textstyle\sum w=1\quad(4)")
    st.latex(r"W=\tfrac{S_{sleep}+S_{activity}+S_{nutrition}}{3},\quad R(W)=\begin{cases}\text{High (needs attention)}&W<50\\ \text{Moderate}&50\le W<70\\ \text{Low (on track)}&W\ge70\end{cases}\quad(5,6)")
    st.latex(r"\hat{p}(\text{relevant}\mid x,c)=\tfrac{1}{B}\sum_{b=1}^{B}T_b(x,c)\;\;(\text{soft vote of Eq. 7}),\qquad f(x)=\phi_0+\sum_j\phi_j\quad(8)")
    st.markdown("""
**Documented substitutions (the DataPort file differs from MHMS):**
- *F* (fruit & veg) → share of main meals eaten; *B* → breakfast on share of days; *D* (sweetened drinks, adverse)
  → *H* hydration (beneficial; L/U = 5th/95th percentile of the **training** children).
- Screen time is used in recommendation rules and features, not inside *W* (allowed by Sec. V-L).
- The energy-related value is a MET-minute **index**, never a calorie number (Sec. V-M).
- Ranking uses the RF's averaged tree votes (probability) instead of the hard mode in Eq. (7), so candidates can be ordered.
""")
