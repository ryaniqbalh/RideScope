"""RideScope · Group 08. Run with python -m streamlit run app.py."""

import pandas as pd
import streamlit as st

import demand as d
import plots as plot
from ui import (
    ASSETS,
    chart,
    download,
    footer,
    header,
    legend,
    note,
    stats,
    table,
    title,
)

st.set_page_config(
    page_title="RideScope · Bike sharing demand",
    page_icon=str(ASSETS / "logo.svg"),
    layout="wide",
    initial_sidebar_state="collapsed",
)
load_history = st.cache_data(show_spinner=False)(d.history)
load_model = st.cache_resource(show_spinner="Loading the hourly model…")(d.read_model)
get_projection = st.cache_data(show_spinner=False)(d.projections)
get_validation = st.cache_data(show_spinner=False)(d.validation)
get_test = st.cache_data(show_spinner=False)(d.test_results)

# Streamlit normally discards widget keys when their view is not rendered.
# Preserve just our controls across view changes, never button state.
for name in list(st.session_state):
    if name.startswith(("ov_", "pr_", "fc_")) or name == "scenario":
        st.session_state[name] = st.session_state[name]


def reset(prefix):
    # A reset must also send the new values back to the browser. Deleting a
    # widget key alone can leave a stale selection in the frontend.
    if prefix == "ov_":
        for field in ("year", "month", "season", "day"):
            st.session_state["ov_" + field] = -1
    else:
        st.session_state.pop("pr_saved", None)
        st.session_state.update(
            pr_weather=1,
            pr_season=2,
            pr_day="Working day",
            pr_hour=8,
            pr_temp=0.55,
            pr_year=2012,
            pr_month=6,
            pr_weekday=3,
            pr_hum=60,
            pr_wind=0.18,
            pr_linked=True,
            pr_feels=0.55,
            pr_prev_season=2,
        )


def overview(frame):
    with st.container(key="filters"):
        a, b, c, e, r = st.columns([1, 1, 1, 1.16, 0.68], vertical_alignment="center")
        opts = {"label_visibility": "collapsed"}
        year = a.selectbox(
            "Year",
            [-1, 2011, 2012],
            format_func=lambda v: str(v) if v != -1 else "All years",
            key="ov_year",
            **opts,
        )
        month = b.selectbox(
            "Month",
            [-1, *range(1, 13)],
            format_func=lambda v: d.MONTHS[v] if v != -1 else "All months",
            key="ov_month",
            **opts,
        )
        season = c.selectbox(
            "Season",
            [-1, *d.SEASONS],
            format_func=lambda v: d.SEASONS.get(v, "All seasons"),
            key="ov_season",
            **opts,
        )
        day = e.selectbox(
            "Day type",
            [-1, 1, 0],
            format_func=lambda v: d.DAY_TYPES.get(v, "All day types"),
            key="ov_day",
            **opts,
        )
        r.button("Reset", icon=":material/restart_alt:", width="stretch", on_click=reset, args=("ov_",))
    sub = d.subset(frame, *(None if v == -1 else v for v in (year, month, season, day)))
    if sub.empty:
        st.info(
            "No recorded hours match this combination. Try another season or reset the filters.",
            icon=":material/filter_alt_off:",
        )
        return
    hours = sub.groupby("hr").cnt.mean()
    months = sub.groupby("period").cnt.sum()
    peak_h, peak_m = hours.idxmax(), months.idxmax()
    n = len(months)
    stats(
        [
            ("Total rentals", f"{sub.cnt.sum():,}", f"{len(sub):,} recorded hours", "rides"),
            ("Hourly average", f"{sub.cnt.mean():,.1f}", "Rentals per recorded hour", "bars"),
            ("Busiest hour", f"{peak_h:02d}:00", f"{hours.max():,.1f} rentals on average", "time"),
            (
                "Peak month" if n > 1 else "Selected month",
                peak_m.strftime("%b %Y"),
                f"{months.max():,} rentals",
                "calendar",
            ),
        ]
    )
    left, right = st.columns([1.7, 1])
    with left.container(key="box_trend"):
        title(
            "Monthly rentals",
            "Total rentals in the selected months",
            f"{n} month{'s' if n != 1 else ''}",
        )
        chart(plot.months(sub), "monthly")
    with right.container(key="box_season"):
        title("Rentals by season", "Total rentals within the selection")
        chart(plot.seasons(sub), "season")
    left, right = st.columns([1.7, 1])
    with left.container(key="box_hours"):
        title("Hourly demand", "Mean rentals per observed hour, by day type")
        legend(
            [
                (d.DAY_TYPES[k], color, "line")
                for k, color in [(1, plot.TEAL), (0, plot.BLUE)]
                if k in sub.workingday.values
            ]
        )
        chart(plot.profiles(sub), "hourly")
    with right.container(key="box_weather"):
        title("Weather conditions", "Rental rate and sample size")
        w = sub.groupby("weathersit").cnt.agg(["size", "mean"])
        table(
            ["Weather", "Hours", "Mean / hr"],
            [(d.WEATHER[k], f"{row['size']:,.0f}", f"{row['mean']:,.1f}") for k, row in w.iterrows()],
            2,
        )
        if 4 in w.index:
            note("The dataset contains only three severe-weather hours. Use caution with this average.")
        else:
            note("Averages include recorded hours only. Day type and season also vary with weather.")
    with st.expander("Data coverage and downloads", icon=":material/database:"):
        st.write(
            "The UCI hourly file has 17,379 rows and 17 original attributes. Of 17,544 possible hours across 731 days, 165 are absent. They are excluded, never filled as zero. Rental counts cover the entire network, with no station or rider identifiers."
        )
        st.write(
            "The season labels follow the UCI variable table and the notebook’s final evaluation. March, June, September and December each cross a season boundary. Filtering can leave partial months. The busiest hour uses mean demand by clock hour."
        )
        download(
            sub.drop(columns=["year", "period"]), "ridescope_history.csv", "Download filtered hours"
        )


def controls(frame):
    title("Operating conditions", "Adjust the inputs to recalculate demand.")
    a, b = st.columns([1.25, 1])
    weather = a.selectbox(
        "Weather",
        [1, 2, 3],
        format_func={1: "Clear", 2: "Mist / cloud", 3: "Rain / snow"}.get,
        key="pr_weather",
        help="Clear includes partly cloudy skies. Rain / snow covers light precipitation. Only three severe-weather observations exist, so that condition is excluded from this simulator.",
    )
    season = b.selectbox("Season", list(d.SEASONS), index=1, format_func=d.SEASONS.get, key="pr_season")
    kind = st.selectbox("Day type", ["Working day", "Weekend", "Public holiday"], key="pr_day")
    hour = st.slider("Hour of day", 0, 23, 8, format="%02d:00", key="pr_hour")
    temp = st.slider(
        "Temperature index",
        0.02,
        1.0,
        0.55,
        0.01,
        key="pr_temp",
        help="Normalized UCI temperature. For hourly data, °C ≈ index × 47 − 8.",
    )
    default_month = d.REF_MONTH[season]
    weekdays = [6, 0] if kind == "Weekend" else [3, 1, 2, 4, 5]
    if kind == "Public holiday":
        weekdays += [0, 6]
    with st.expander("Calendar and weather details"):
        options = sorted(frame.loc[frame.season == season, "mnth"].unique().tolist())
        if (
            st.session_state.get("pr_month", default_month) not in options
            or st.session_state.get("pr_prev_season") != season
        ) and "pr_month" in st.session_state:
            st.session_state.pr_month = default_month
        st.session_state.pr_prev_season = season
        if st.session_state.get("pr_weekday", weekdays[0]) not in weekdays:
            st.session_state.pr_weekday = weekdays[0]
        a, b = st.columns(2)
        year = a.selectbox("Year context", [2012, 2011], key="pr_year")
        month = b.selectbox(
            "Month",
            options,
            index=options.index(default_month),
            format_func=lambda v: d.MONTHS[v],
            key="pr_month",
        )
        weekday = st.selectbox("Weekday", weekdays, format_func=lambda v: d.DAYS[v], key="pr_weekday")
        hum = st.slider("Relative humidity (%)", 1, 100, 60, key="pr_hum")
        wind = st.slider("Wind speed index", 0.0, 0.85, 0.18, 0.01, key="pr_wind")
        linked = st.checkbox("Use temperature index for feels-like index", True, key="pr_linked")
        feels = temp if linked else st.slider("Feels-like index", 0.01, 1.0, 0.55, 0.01, key="pr_feels")
        st.caption(
            "The linked index follows the Colab approximation. The two temperature indices have different physical scales."
        )
        st.caption(
            "The calendar describes a hypothetical day. A holiday selection is an assumption, not a date lookup."
        )
    pin, clear = st.columns([1.45, 1])
    saved = "pr_saved" in st.session_state
    if pin.button(
        "Unpin" if saved else "Pin comparison",
        icon=":material/keep_off:" if saved else ":material/keep:",
        width="stretch",
        key="save_button",
        help="Save this 24-hour profile, then change one condition. Both profiles use the same selected hour.",
    ):
        if saved:
            del st.session_state["pr_saved"]
        else:
            st.session_state.pr_saved = "capture"
        st.rerun()
    clear.button("Reset", icon=":material/restart_alt:", on_click=reset, args=("pr_",), width="stretch")
    return hour, d.scenario_rows(
        season,
        kind == "Working day",
        weather,
        temp,
        hum / 100,
        wind,
        feels,
        year,
        month,
        weekday,
        kind == "Public holiday",
    )


def prediction(frame):
    test = get_test(frame)
    left, right = st.columns([1, 1.85])
    with left.container(key="box_inputs"):
        hour, rows = controls(frame)
    pred = d.predict(load_model(), rows)
    row = rows.iloc[hour]
    peak = int(pred.argmax())
    if isinstance(st.session_state.get("pr_saved"), str):
        st.session_state.pr_saved = (pred.copy(), rows.copy())
    saved = st.session_state.get("pr_saved")
    with right.container(key="box_result"):
        title(
            "Estimated demand",
            f"{d.DAYS[int(row.weekday)]} · {d.MONTHS[int(row.mnth)]} {2011 + int(row.yr)} context · {row.temp * 47 - 8:.1f} °C · {row.hum:.0%} humidity",
            "Gradient Boosting",
        )
        st.html(
            f'<div class="resultRow"><div><div class="hint">Selected hour · {hour:02d}:00</div><div class="value">{pred[hour]:,.0f} <span>rentals</span></div></div><div class="side"><div class="hint">Peak hour · {peak:02d}:00</div><b>{pred[peak]:,.0f} rentals</b></div></div>'
        )
        title("24-hour profile", "The selected hour is highlighted. Other conditions stay fixed.")
        if saved is not None:
            old, original = saved
            change = round(pred[hour]) - round(old[hour])
            ref = original.iloc[hour]
            legend(
                [
                    ("Current", plot.TEAL, ""),
                    (f"Pinned · {old[hour]:,.0f} at {hour:02d}:00", plot.BLUE, "dash"),
                    (f"Change · {change:+,} rentals", plot.INK, ""),
                ]
            )
            st.caption(
                f"Pinned conditions · {d.DAYS[int(ref.weekday)]}, {d.MONTHS[int(ref.mnth)]} {2011 + int(ref.yr)} · {d.DAY_TYPES[int(ref.workingday)]} · {d.SEASONS[int(ref.season)]} · {d.WEATHER[int(ref.weathersit)]} · {ref.temp * 47 - 8:.1f} °C · {ref.hum:.0%} humidity"
            )
        chart(plot.predicted(pred, hour, saved[0] if saved is not None else None), "prediction")
        if row.workingday and hour in d.COMMUTE:
            by_period = (test.cnt - test.predicted).abs().groupby(test.Period).mean()
            note(
                f"<b>Commuting peak.</b> Held-out MAE was {by_period['Commuting peak']:.2f} rentals during these hours, compared with {by_period['Other hours']:.2f} at other times.",
                True,
            )
        else:
            note(
                "A scenario under 2011–2012 conditions. The estimate covers network rentals, not the number of bicycles at a station."
            )
    scores = d.measure(test.cnt, test.predicted)
    with st.container(key="box_accuracy"):
        title("Model performance", "Held-out test · 7 Aug – 31 Dec 2012 · 3,488 hours")
        table(
            ["Metric", "Test result", "Group target", "Status"],
            [
                ("MAE", f"{scores['MAE']:.2f} rentals / hr", "—", "Reference"),
                (
                    "RMSE",
                    f"{scores['RMSE']:.2f} rentals / hr",
                    "≤ 45",
                    "Met" if scores["RMSE"] <= 45 else "Not met",
                ),
                ("R²", f"{scores['R2']:.4f}", "≥ 0.90", "Met" if scores["R2"] >= 0.90 else "Not met"),
            ],
        )
        with st.expander("View errors by group and model explanation"):
            choice = st.selectbox(
                "Compare errors by", ["Period", "Day type", "Season", "Weather"], key="pr_group"
            )
            result = []
            for k, v in test.groupby(choice):
                m = d.measure(v.cnt, v.predicted)
                result.append(
                    [k, f"{len(v):,}", f"{m['MAE']:.2f}", f"{m['RMSE']:.2f}", f"{m['Bias']:+.2f}"]
                )
            table([choice, "Hours", "MAE", "RMSE", "Bias"], result)
            st.caption(
                "Bias = predicted minus observed rentals. Negative values mean underestimation. Only groups present in the test set appear. Commuting peaks start at 07, 08, 09, 17, 18 and 19 on working days."
            )
            st.write(
                "The team used five time-ordered folds on 13,891 training hours. The Optuna-tuned Gradient Boosting model (E10) recorded a CV RMSE of 69.63 ± 14.91. The separate test metrics above stay fixed when inputs change."
            )
            st.image(
                str(ASSETS / "shap.png"),
                width=580,
                caption="Group 08 notebook · SHAP values from 800 test rows. Positive values raise the model estimate. This is a global summary, not an explanation for a single selected hour.",
            )
            st.caption(
                "The model excludes the target, casual and registered rentals, the row ID and the raw date. It uses calendar, weather and derived features. Sudden disruptions and current market changes are outside this simulation."
            )
        out = rows.copy()
        out["estimated_rentals"] = pred
        out["selected_hour"] = out.hr == hour
        if saved is not None:
            out["pinned_rentals"] = saved[0]
            out = pd.concat([out, saved[1].drop(columns=["hr"]).add_prefix("pinned_")], axis=1)
        download(out, "ridescope_hourly_scenario.csv", "Download hourly estimates")


def projection(frame):
    with st.container(key="box_controls"):
        l, r = st.columns([1.6, 1.1], vertical_alignment="center")
        with l:
            title("Demand scenario", "Apply a change to all six forecast months.")
        choice = r.radio(
            "Demand scenario",
            ["Baseline", "+10% demand"],
            horizontal=True,
            key="scenario",
            width="stretch",
            label_visibility="collapsed",
        )
    growth = choice != "Baseline"
    fc = get_projection(growth)
    hist = frame.groupby("period").cnt.sum()
    total = fc.active.sum()
    change = total - fc.Holt_Winters.sum()
    peak = fc.loc[fc.active.idxmax()]
    val = get_validation()
    metrics = [d.measure(val.Observed, val[c]) for c in ("Seasonal_Naive", "Holt_Winters")]
    mape = metrics[1]["MAPE"]
    stats(
        [
            ("Projected rentals", f"{total:,.0f}", "Jan – Jun 2013", "rides"),
            ("Extra rentals", f"{change:+,.0f}" if growth else "0", "Compared with baseline", "trend"),
            (
                "Peak month",
                peak.Month.strftime("%b %Y"),
                f"{peak.active:,.0f} projected rentals",
                "calendar",
            ),
            ("Validation MAPE", f"{mape:.2f}%", "Holt-Winters · target ≤ 15%", "check"),
        ]
    )
    with st.container(key="box_projection"):
        a, b, c = st.columns([2.2, 1, 0.8], vertical_alignment="center")
        with a:
            title(
                "Monthly rentals and forecast",
                "Observed through December 2012 · Holt-Winters forecast from January 2013",
            )
        with b:
            naive = st.toggle("Compare seasonal naïve", key="fc_naive")
        focus = c.toggle(
            "Focus on 2013",
            key="fc_focus",
            help="Show the final six observed months and all six projected months.",
        )
        keys = [("Observed", plot.TEAL, "line"), ("Baseline", plot.BLUE, "dash")]
        if growth:
            keys.append(("+10% demand", plot.ORANGE, "dash"))
        keys.append(
            (
                "Scaled 95% range (approx.)" if growth else "Approx. 95% range",
                "#f6d8b7" if growth else "#c9d8fb",
                "",
            )
        )
        if naive:
            keys.append(("Seasonal naïve", "#727a8c", "dash"))
        legend(keys)
        chart(plot.projection(hist.tail(6) if focus else hist, fc, growth, naive), "forecast")
        if growth:
            note(
                "<b>What if demand rises by 10%?</b> Each monthly estimate and its range are multiplied by 1.10. The observed series and validation scores stay the same."
            )
        else:
            note(
                "The shaded range uses the fitted residual spread and widens with the forecast horizon. It is an approximation based on two years of history."
            )
    with st.container(key="box_months"):
        title("Six-month outlook", "Monthly rentals, rounded for display", choice)
        rows = []
        for x in fc.itertuples():
            entries = [x.Month.strftime("%b %Y"), f"{x.Seasonal_Naive:,.0f}", f"{x.Holt_Winters:,.0f}"]
            if growth:
                entries.append(f"{x.active:,.0f}")
            rows.append(entries + [f"{x.lower:,.0f}", f"{x.upper:,.0f}"])
        table(
            ["Month", "Seasonal naïve", "Baseline"]
            + (["+10% demand"] if growth else [])
            + ["Lower bound", "Upper bound"],
            rows,
            hot=3 if growth else 2,
            up=growth,
        )
        st.caption(
            "Bounds refer to the active scenario. The six-month total uses unrounded monthly estimates."
        )
        out = fc[["Month", "Seasonal_Naive", "Holt_Winters", "active", "lower", "upper"]].copy()
        out.insert(1, "scenario", choice)
        download(
            out,
            "ridescope_projection_" + ("plus10" if growth else "baseline") + ".csv",
            "Download projection",
        )
    with st.container(key="box_validation"):
        title("Forecast validation", "Train on Jan 2011 – Jun 2012 · Validate on Jul – Dec 2012")
        table(
            ["Method", "MAE", "RMSE", "MAPE", "Target ≤ 15%"],
            [
                [
                    name,
                    f"{m['MAE']:,.1f}",
                    f"{m['RMSE']:,.1f}",
                    f"{m['MAPE']:.2f}%",
                    "Met" if m["MAPE"] <= 15 else "Not met",
                ]
                for name, m in zip(["Seasonal naïve", "Holt-Winters"], metrics)
            ],
        )
        with st.expander("Inspect the validation months and range calculation"):
            table(
                ["Month", "Observed", "Seasonal naïve", "Holt-Winters"],
                [
                    [
                        x.Month.strftime("%b %Y"),
                        f"{x.Observed:,.0f}",
                        f"{x.Seasonal_Naive:,.0f}",
                        f"{x.Holt_Winters:,.0f}",
                    ]
                    for x in val.itertuples()
                ],
            )
            st.write(
                "Seasonal naïve repeats the same month one year earlier. Additive Holt-Winters uses a trend and a 12-month seasonal cycle. The team refitted it to all 24 months after validation."
            )
            st.write(
                "The baseline range is the estimate ± 1.96 × residual standard deviation × √h, with a lower floor of zero. Here h is the month ahead, from 1 to 6. Coverage was not calibrated on repeated holdouts. The +10% case is a planning assumption, not a separately fitted forecast."
            )
            st.caption(
                "Only one validation window was available. The historical filters on Overview do not retrain or restrict this forecast."
            )


page = header()
try:
    data = load_history()
    {"Overview": overview, "Prediction": prediction, "Projection": projection}[page](data)
except (OSError, ImportError) as exc:
    st.error(
        f"Cannot load a local dashboard resource. Keep the supplied files together and install the pinned requirements. {exc}"
    )
footer()
