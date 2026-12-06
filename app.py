"""Smart Electricity dashboard.   Run:  streamlit run app.py

UI/UX and integration layer. All numbers come from the forecast model (src/forecast.py + src/model.py),
the optimizer and tariff (src/optimizer.py, src/tariff.py) and result files produced by the team.
Nothing on screen is hardcoded; sections that depend on modules not delivered yet say so.
"""
import html as _html
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import src.forecast as fcm
from src.forecast import (get_forecast, load_model, load_history, forecast_for_day,
                          dummy_forecast, get_forecast_interval)
from src.optimizer import Appliance, DEFAULT_APPLIANCES, optimize, load_profile
from src.tariff import TARIFF, CURRENCY, hourly_rates, daily_cost
from src.smart_advisor import build_advice
from src.energy_waste import detect_energy_waste
from src.what_if import simulate
from src.savings_score import compute_savings_score
from ui.data_input import parse_uploaded_csv
from ui.house3d import render_house
from ui.style import (inject_css, brand, kpi_row, banner_bad, tier_of, TIER_COLORS,
                      PURPLE, GREEN, AMBER, RED, MUTED)

st.set_page_config(page_title="Smart Electricity", page_icon="⚡", layout="wide")
inject_css()
REPORTS = Path("reports")


@st.cache_resource
def _model():
    return load_model()


@st.cache_data
def _history():
    return load_history()


@st.cache_data(show_spinner=False)
def _evaluation(_model, _history, step):
    from src.evaluate_savings import evaluate
    days = pd.date_range("2010-01-01", _history.index.max().normalize() - pd.Timedelta(days=1), freq=f"{step}D")
    return evaluate(_model, _history, days)


def show_chart(ch):
    """Full-width chart; works on old and new Streamlit versions."""
    try:
        st.altair_chart(ch, width="stretch")
    except Exception:
        st.altair_chart(ch, use_container_width=True)


def show_df(df):
    try:
        st.dataframe(df, hide_index=True, width="stretch")
    except Exception:
        st.dataframe(df, hide_index=True, use_container_width=True)


def style_chart(ch):
    return (ch.configure_view(strokeWidth=0).configure(background="transparent")
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#2a2255", domainColor="#2a2255")
            .configure_legend(labelColor="#cfc8f5", titleColor=MUTED, orient="bottom"))


model, history = _model(), _history()
rates = hourly_rates()
hours = list(range(24))
can_forecast = model is not None and history is not None

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    brand()
    page = st.radio("Navigate", ["Overview", "3D Home", "Forecast", "Optimization", "Model & Evaluation",
                                 "Smart Advisor"], label_visibility="collapsed")
    st.divider()
    st.caption("INPUT")
    mode = st.radio("Forecast for", ["Pick a date", "Upload CSV"], disabled=not can_forecast, horizontal=True)
    day, uploaded = None, None
    if can_forecast and mode == "Pick a date":
        last = history.index.max().normalize() - pd.Timedelta(days=1)
        first = max(pd.Timestamp("2010-01-01"), history.index.min().normalize() + pd.Timedelta(days=8))
        day = st.date_input("Day", value=min(pd.Timestamp("2010-06-01"), last).date(),
                            min_value=first.date(), max_value=last.date())
    elif can_forecast:
        uploaded = st.file_uploader("Hourly CSV (datetime, kw), at least 8 days", type="csv")
        st.caption("The forecast is for the 24 hours after the last timestamp.")
    st.caption("FLEXIBLE APPLIANCES")
    appliances = []
    for name, kw, dur, pref in DEFAULT_APPLIANCES:
        if st.checkbox(name, value=True):
            c1, c2 = st.columns(2)
            kw_ = c1.number_input("kW", 0.1, 10.0, kw, 0.1, key=f"kw{name}")
            dur_ = c2.number_input("Hours", 1, 8, dur, key=f"d{name}")
            pref_ = st.slider(f"{name}: usual start hour", 0, 24 - int(dur_), min(pref, 24 - int(dur_)), key=f"p{name}")
            appliances.append(Appliance(name, kw_, int(dur_), int(pref_)))

# ------------------------------------------------------------------ forecast
actual, source, label, reason, past = None, "dummy", "dummy profile", None, None
forecast = dummy_forecast()
try:
    if can_forecast and mode == "Pick a date":
        fc, act = forecast_for_day(model, history, day)
        if fc is None:
            reason = "not enough consecutive history before that date, or the day is incomplete"
            st.info("No forecast could be made for that date. Pick another day.")
        else:
            forecast, actual, source, label = fc, act, "model", f"trained model · {day}"
            past = history[history.index < pd.Timestamp(day).normalize()]
    elif can_forecast and uploaded is not None:
        up = parse_uploaded_csv(uploaded)
        forecast, source = get_forecast(model, up)
        if source == "model":
            label, past = f"trained model · next 24 h after {up.index.max()}", up
        else:
            reason = fcm.FALLBACK_REASON
    elif can_forecast:
        reason = "no input yet (upload a CSV or pick a date)"
        st.info("Upload a CSV in the sidebar to get a forecast. Showing a dummy profile meanwhile.")
except Exception as e:
    forecast, actual, source, label, past = dummy_forecast(), None, "dummy", "dummy profile", None
    reason = f"{type(e).__name__}: {e}"
if not can_forecast:
    forecast, source = get_forecast(model, history)
    if source == "dummy":
        reason = fcm.FALLBACK_REASON
forecast = forecast.to_numpy()

if source == "dummy":
    banner_bad("<b>Dummy forecast.</b> These values are a placeholder shape, <b>not predictions from the trained model</b>."
               + (f" Reason: {_html.escape(str(reason))}." if reason else "") + " Every number below is illustrative only.")

# ------------------------------------------------------------------ optimize
rows, _, _ = optimize(appliances, rates)
usual_app_load = load_profile(appliances, [r["preferred_start"] for r in rows])
opt_app_load = load_profile(appliances, [r["optimal_start"] for r in rows])
cost_before = daily_cost(usual_app_load, rates)
cost_after = daily_cost(opt_app_load, rates)
saving = cost_before - cost_after
sched = pd.DataFrame(rows)
tiers = [tier_of(r, list(rates)) for r in rates]


def load_chart():
    df = pd.DataFrame({"Hour": hours, "Usual appliance schedule": usual_app_load, "Optimized appliance schedule": opt_app_load,
                       "Forecast only": forecast}).melt("Hour", var_name="Series", value_name="kW")
    scale = alt.Scale(domain=["Usual appliance schedule", "Optimized appliance schedule", "Forecast only"], range=[AMBER, GREEN, "#8c82c8"])
    lines = alt.Chart(df).mark_line(strokeWidth=2.5, interpolate="monotone").encode(
        x=alt.X("Hour:Q", axis=alt.Axis(values=list(range(0, 24, 3)), title="Hour of day")),
        y=alt.Y("kW:Q", title="kW"), color=alt.Color("Series:N", scale=scale),
        strokeDash=alt.condition(alt.datum.Series == "Forecast only", alt.value([5, 4]), alt.value([0])),
        tooltip=["Hour", "Series", alt.Tooltip("kW:Q", format=".2f")])
    return style_chart(lines.properties(height=320))


def tariff_chart():
    df = pd.DataFrame({"Hour": hours, "Price": rates, "Tier": tiers})
    ch = alt.Chart(df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("Hour:O", title="Hour of day"), y=alt.Y("Price:Q", title=f"{CURRENCY}/kWh"),
        color=alt.Color("Tier:N", scale=alt.Scale(domain=[t for t in TIER_COLORS if t in set(tiers)],
                                                  range=[c for t, c in TIER_COLORS.items() if t in set(tiers)])),
        tooltip=["Hour", alt.Tooltip("Price:Q", format=".2f"), "Tier"])
    return style_chart(ch.properties(height=220))


def timeline_chart():
    recs = []
    for r in rows:
        recs.append({"Appliance": f"{r['appliance']} · usual", "Start": r["preferred_start"],
                     "End": r["preferred_start"] + r["duration_h"], "Schedule": "Usual"})
        recs.append({"Appliance": f"{r['appliance']} · optimized", "Start": r["optimal_start"],
                     "End": r["optimal_start"] + r["duration_h"], "Schedule": "Optimized"})
    ch = alt.Chart(pd.DataFrame(recs)).mark_bar(cornerRadius=5, height=18).encode(
        x=alt.X("Start:Q", scale=alt.Scale(domain=[0, 24]), axis=alt.Axis(values=list(range(0, 25, 3)), title="Hour of day")),
        x2="End:Q", y=alt.Y("Appliance:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
        color=alt.Color("Schedule:N", scale=alt.Scale(domain=["Usual", "Optimized"], range=[AMBER, GREEN])),
        tooltip=["Appliance", "Start", "End"])
    return style_chart(ch.properties(height=alt.Step(30)))


st.title({"Overview": "Overview", "3D Home": "3D Home", "Forecast": "24-hour forecast",
          "Optimization": "Schedule optimization", "Model & Evaluation": "Model & evaluation",
          "Smart Advisor": "Smart Advisor"}[page])
st.caption(f"Forecast source: {label}")

# ------------------------------------------------------------------ pages
if page == "Overview":
    kpi_row([
        ("Cost, usual schedule", f"{CURRENCY}{cost_before:.2f}", "per day", ""),
        ("Cost, optimized", f"{CURRENCY}{cost_after:.2f}", "per day", ""),
        ("Daily saving", f"{CURRENCY}{saving:.2f}",
         f"{saving / cost_before * 100:.1f}% of estimated appliance cost" if cost_before else "", "accent"),
        ("Peak appliance load", f"{opt_app_load.max():.2f} kW",
         f"{opt_app_load.max() - usual_app_load.max():+.2f} kW vs usual", ""),
    ])
    if any(r["note"] for r in rows):
        st.warning("Some appliances could not fit within their requested scheduling windows.")
    st.subheader("Load profile")
    show_chart(load_chart())
    st.markdown('<span class="note">Appliance costs are simulations using the assumed appliance ratings and tariff. The household forecast is shown separately; it is not used to calculate appliance costs or whole-house savings.</span>', unsafe_allow_html=True)

elif page == "3D Home":
    if not appliances:
        st.info("Select at least one appliance in the sidebar to see it in the 3D home.")
    render_house(forecast, rates, rows, CURRENCY, label)
    st.markdown('<span class="note">Drag the slider or press Play to move through the day. Appliance load and household forecast are displayed separately; they are not combined into an inferred whole-house load.</span>',
                unsafe_allow_html=True)

elif page == "Forecast":
    interval = None
    if source == "model" and past is not None:
        try:
            interval = get_forecast_interval(model, past)
        except Exception:
            interval = None
    kpi_row([
        ("Forecast peak", f"{forecast.max():.2f} kW", f"at {int(forecast.argmax()):02d}:00", ""),
        ("Forecast minimum", f"{forecast.min():.2f} kW", f"at {int(forecast.argmin()):02d}:00", ""),
        ("Forecast energy", f"{forecast.sum():.1f} kWh", "next 24 hours", ""),
        ("Source", "Model" if source == "model" else "Dummy", label, "good" if source == "model" else "bad"),
    ])
    fdf = pd.DataFrame({"Hour": hours, "Forecast": forecast})
    if actual is not None:
        fdf["Actual"] = actual.to_numpy()
    long = fdf.melt("Hour", var_name="Series", value_name="kW")
    lines = alt.Chart(long).mark_line(strokeWidth=2.5, interpolate="monotone").encode(
        x=alt.X("Hour:Q", axis=alt.Axis(values=list(range(0, 24, 3)))), y=alt.Y("kW:Q", title="kW"),
        color=alt.Color("Series:N", scale=alt.Scale(domain=["Forecast", "Actual"], range=[PURPLE, GREEN])),
        tooltip=["Hour", "Series", alt.Tooltip("kW:Q", format=".2f")])
    chart = lines
    if interval is not None and set(hours) <= set(interval.index):
        band = pd.DataFrame({"Hour": hours, "lower": interval["lower_kw"].reindex(hours).to_numpy(),
                             "upper": interval["upper_kw"].reindex(hours).to_numpy()})
        chart = alt.Chart(band).mark_area(opacity=0.22, color=PURPLE, interpolate="monotone").encode(
            x="Hour:Q", y=alt.Y("lower:Q", title="kW"), y2="upper:Q") + lines
    show_chart(style_chart(chart.properties(height=340)))
    if interval is not None:
        cov = REPORTS / "interval_coverage.csv"
        extra = ""
        if cov.exists():
            c = pd.read_csv(cov)["coverage"].mean()
            extra = f" On the 2010 test set the interval covered the actual load {c * 100:.0f}% of the time on average (reports/interval_coverage.csv)."
        st.markdown(f'<span class="note">Shaded band = 80% prediction interval (forecast plus validation-year residual quantiles per hour).{extra}</span>',
                    unsafe_allow_html=True)
    elif source == "model":
        st.markdown('<span class="note">Prediction interval not available (models/residual_quantiles.json missing).</span>',
                    unsafe_allow_html=True)
    if actual is not None:
        err = fdf["Forecast"] - fdf["Actual"]
        st.markdown(f"**Backtest for {day}:** MAE {err.abs().mean():.3f} kW · RMSE {(err ** 2).mean() ** 0.5:.3f} kW "
                    f"(one day only, not the overall model accuracy).")
    st.markdown('<span class="note">Prototype note: the dataset is historical (Dec 2006 to Nov 2010, one household). '
                'The forecast covers the 24 hours after the selected day or the last timestamp of the uploaded data. '
                'Real use would need live meter readings.</span>', unsafe_allow_html=True)

elif page == "Optimization":
    st.subheader("Tariff")
    show_chart(tariff_chart())
    st.subheader("When each appliance runs")
    if rows:
        show_chart(timeline_chart())
        show_df(sched)
        st.download_button("Download schedule (CSV)", sched.to_csv(index=False), "schedule.csv", "text/csv")
        if any(r["note"] for r in rows):
            st.warning("Some appliances cannot fit under the power limit (see the note column).")
    else:
        st.info("Select at least one appliance in the sidebar.")
    st.subheader("Savings on past test days")
    if can_forecast:
        step = st.select_slider("Evaluate every N-th day of 2010", [30, 14, 7, 1], value=14)
        if st.button("Run evaluation"):
            with st.spinner("Forecasting and scheduling each test day..."):
                st.session_state["eval"] = (step, _evaluation(model, history, step))
        if "eval" in st.session_state:
            stp, ev = st.session_state["eval"]
            if ev.empty:
                st.info("No days could be evaluated.")
            else:
                kpi_row([("Days evaluated", f"{len(ev)}", "historical test days", ""),
                         ("Mean daily appliance saving", f"{CURRENCY}{ev.appliance_saving.mean():.2f}",
                          f"{ev.appliance_saving_pct.mean():.1f}% of estimated appliance cost", "accent"),
                         ("Forecast MAE", f"{ev.forecast_mae.mean():.3f} kW", "mean over these days", "")])
                st.caption("Savings are simulated appliance-only tariff estimates, not measured household bill savings.")
                show_df(ev)
    else:
        st.info("Needs the trained model and the dataset.")

elif page == "Model & Evaluation":
    st.caption("All values are read from the result files in reports/ produced by the ML pipeline. Nothing is typed in.")
    mm, ph, fi, cv = (REPORTS / n for n in ("model_metrics.csv", "per_horizon_metrics.csv",
                                            "feature_importance.csv", "interval_coverage.csv"))
    if mm.exists():
        mdf = pd.read_csv(mm)
        st.subheader("Model comparison (2010 test set)")
        if "val_RMSE" in mdf.columns and mdf["val_RMSE"].notna().any():
            best = mdf.loc[mdf["val_RMSE"].idxmin(), mdf.columns[0]]
            st.markdown(f'<span class="chip">Selected by lowest validation RMSE: {best}</span>', unsafe_allow_html=True)
        show_df(mdf.round(3).apply(lambda c: c.map(lambda v: "n/a" if pd.isna(v) else str(v)) if c.isna().any() else c))
        if "RMSE" in mdf.columns:
            mdf = mdf.assign(Type=mdf[mdf.columns[0]].map(lambda n: "Baseline" if str(n).startswith("baseline") else "ML model"))
            show_chart(style_chart(alt.Chart(mdf).mark_bar(cornerRadius=5).encode(
                x=alt.X(f"{mdf.columns[0]}:N", title=None, sort=None, axis=alt.Axis(labelAngle=-20)),
                y=alt.Y("RMSE:Q", title="Test RMSE (kW)"),
                color=alt.Color("Type:N", scale=alt.Scale(domain=["Baseline", "ML model"], range=["#8c82c8", GREEN])),
                tooltip=list(mdf.columns)).properties(height=280)))
    else:
        st.info("Model comparison not available yet (reports/model_metrics.csv).")
    if ph.exists():
        pdf = pd.read_csv(ph)
        st.subheader("Error by forecast horizon")
        show_chart(style_chart(alt.Chart(pdf).mark_line(strokeWidth=2.5).encode(
            x=alt.X("horizon:Q", title="Hours ahead"), y=alt.Y("RMSE:Q", title="RMSE (kW)"),
            color=alt.Color("model:N", title=None), tooltip=list(pdf.columns)).properties(height=300)))
    if fi.exists():
        fdf = pd.read_csv(fi)
        fdf = fdf.rename(columns={fdf.columns[0]: "feature"})
        models_fi = [c for c in fdf.columns if c != "feature"]
        st.subheader("Feature importance")
        pick = st.radio("Model", models_fi, horizontal=True)
        top = fdf[["feature", pick]].sort_values(pick, ascending=False).head(15)
        show_chart(style_chart(alt.Chart(top).mark_bar(color=GREEN, cornerRadius=5).encode(
            y=alt.Y("feature:N", sort="-x", title=None), x=alt.X(f"{pick}:Q", title="importance"),
            tooltip=list(top.columns)).properties(height=380)))
        st.caption("Feature importance shows what the model relies on, not what causes consumption.")
    if cv.exists():
        cdf = pd.read_csv(cv)
        st.subheader("Prediction interval coverage")
        line = alt.Chart(cdf).mark_line(strokeWidth=2.5, color=PURPLE).encode(
            x=alt.X("horizon:Q", title="Hours ahead"), y=alt.Y("coverage:Q", title="Share of actual values inside the 80% interval",
                                                               scale=alt.Scale(domain=[0, 1])), tooltip=list(cdf.columns))
        target = alt.Chart(pd.DataFrame({"y": [0.8]})).mark_rule(color=RED, strokeDash=[4, 4]).encode(y="y:Q")
        show_chart(style_chart((line + target).properties(height=240)))
        st.caption("Dashed line = the 80% target.")
    figs = [REPORTS / "figures" / f for f in ("06_feature_importance.png", "07_pred_vs_actual.png")]
    figs = [f for f in figs if f.exists()]
    if figs:
        with st.expander("Figures from the ML report"):
            for f in figs:
                st.image(str(f))

else:  # Smart Advisor
    advice = build_advice(forecast, source, appliances, rows, rates)
    waste = detect_energy_waste(forecast, source, appliances, rows, rates)
    score = compute_savings_score(forecast, source, appliances, rows, rates)

    def money(value):
        return f"{CURRENCY}{value:.2f}"

    st.subheader("Your appliance savings overview")

    if advice["status"] == "unavailable":
        st.warning(advice["label"])
    elif advice["summary"] is None:
        st.info("Select at least one flexible appliance in the sidebar.")
    else:
        summary = advice["summary"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Usual appliance cost", money(summary["cost_before"]), "per day")
        c2.metric("Optimized appliance cost", money(summary["cost_after"]), "per day")
        c3.metric("Estimated daily saving", money(summary["saving"]),
                  f'{summary["saving_pct"]:.1f}%')
        c4.metric(
            "Savings score",
            f'{score["score"]:.0f}/100' if score["score"] is not None else "N/A",
            score["interpretation"] or "Not available",
        )

    st.caption(advice["label"])
    st.caption(
        "These are appliance-only simulations based on entered appliance ratings "
        "and assumed tariffs, not measured household bill savings."
    )

    st.subheader("Smart Energy Advisor")
    if advice["recommendations"]:
        for rec in advice["recommendations"]:
            with st.expander(f'{rec["priority"].upper()} · {rec["title"]}'):
                st.write(rec["message"])
                if rec["appliances"]:
                    st.caption("Appliances: " + ", ".join(rec["appliances"]))
    else:
        st.info("No recommendations are available for the current inputs.")

    st.subheader("Energy Waste Detective")
    if waste["status"] == "unavailable":
        st.info(waste["label"])
    elif waste["findings"]:
        for finding in waste["findings"]:
            with st.expander(f'{finding["severity"].upper()} · {finding["title"]}'):
                st.write(finding["explanation"])
                st.write("Suggested action: " + finding["suggested_action"])
    else:
        st.info("No potential scheduling issues were detected.")

    st.subheader("What-If Simulator")
    scenario_changes = {}

    washer = next((a for a in appliances if "wash" in a.name.lower()), None)
    ev = next((a for a in appliances if "ev" in a.name.lower()), None)

    if washer is not None:
        scenario_changes[f"Remove {washer.name}"] = {"remove": [washer.name]}

    if ev is not None:
        scenario_changes[f"Increase {ev.name} power by 25%"] = {
            "overrides": {
                ev.name: {"power_kw": round(ev.power_kw * 1.25, 2)}
            }
        }

    if scenario_changes:
        what_if = simulate(appliances, forecast, source, scenario_changes, rates)
        for name, result in what_if["scenarios"].items():
            with st.expander(name):
                if "cost_after" not in result:
                    st.info(result["label"])
                else:
                    st.write(f'Usual cost: {money(result["cost_before"])} per day')
                    st.write(f'Optimized cost: {money(result["cost_after"])} per day')
                    st.write(f'Estimated saving: {money(result["saving"])} per day')
                    comparison = result["vs_baseline"]
                    if comparison is not None:
                        st.write(
                            "Saving change vs baseline: "
                            + money(comparison["saving_diff"])
                        )
                    if result["violations"]:
                        st.warning(
                            "Scenario limitations: "
                            + ", ".join(v["type"] for v in result["violations"])
                        )
    else:
        st.info("Select a washing machine or EV appliance to explore What-If scenarios.")

    st.subheader("Important limitations")
    for caveat in advice["caveats"]:
        st.caption("• " + caveat)
    for limitation in waste["limitations"]:
        st.caption("• " + limitation)
