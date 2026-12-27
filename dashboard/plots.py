"""Plotly figures rendered by native Streamlit chart widgets."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from demand import DAY_TYPES, SEASONS

INK, GRAY, GRID = "#163E35", "#607571", "#E7ECEB"
TEAL, BLUE, ORANGE = "#088460", "#4367bd", "#C7601C"
MINT = "#8CCFB5"
FONT = '"Source Sans", "Source Sans Pro", Arial, sans-serif'
CONF = {
    "displayModeBar": False,
    "scrollZoom": False,
    "responsive": True,
    "doubleClick": False,
    "displaylogo": False,
}


def base(height=250):
    f = go.Figure()
    f.update_layout(
        height=height,
        template="none",
        showlegend=False,
        font={"family": FONT, "size": 12, "color": GRAY},
        margin={"l": 5, "r": 13, "b": 3, "t": 12},
        hovermode="closest",
        hoverlabel={"bgcolor": INK, "font_size": 13, "font_color": "white", "bordercolor": INK},
        plot_bgcolor="#ffffff",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    f.update_xaxes(
        fixedrange=True,
        showgrid=False,
        zeroline=False,
        ticklen=8,
        tickcolor="rgba(0,0,0,0)",
        automargin=True,
    )
    f.update_yaxes(
        fixedrange=True,
        gridcolor=GRID,
        zeroline=False,
        ticklen=6,
        tickcolor="rgba(0,0,0,0)",
        gridwidth=1,
        nticks=5,
        automargin=True,
        rangemode="tozero",
    )
    return f


def months(frame):
    f = base()
    m = frame.groupby("period").cnt.sum()
    labels = m.index.strftime("%b %Y")
    x = np.arange(len(m))
    # Discontinuous filtered windows must not imply observations between them.
    continuous = len(m) > 1 and (np.diff(m.index.to_period("M").asi8) == 1).all()
    tt = "<b>%{customdata}</b><br>%{y:,.0f} rentals<extra></extra>"
    if continuous:
        f.add_scatter(
            x=x,
            y=m.to_numpy(),
            mode="lines+markers",
            line={"color": TEAL, "width": 3},
            marker={"size": 7, "color": "white", "line": {"width": 2, "color": TEAL}},
            fill="tozeroy",
            fillgradient={
                "type": "vertical",
                "colorscale": [[0, "rgba(27,175,122,0.01)"], [1, "rgba(27,175,122,0.24)"]],
            },
            customdata=labels,
            hovertemplate=tt,
        )
    else:
        f.add_bar(
            x=x,
            y=m.to_numpy(),
            marker_color=TEAL,
            marker_cornerradius=5,
            width=0.48,
            customdata=labels,
            hovertemplate=tt,
        )
    top = m.argmax()
    f.add_annotation(
        x=top,
        y=m.iloc[top],
        showarrow=False,
        yshift=19,
        text=f"<b>{m.iloc[top]:,}</b>",
        font_size=12,
        font_color=INK,
        xanchor="right"
        if len(m) > 3 and top == len(m) - 1
        else "left"
        if len(m) > 3 and top == 0
        else "center",
    )
    step = max(1, int(np.ceil(len(m) / 7)))
    f.update_xaxes(
        tickvals=x[::step],
        ticktext=[t.strftime("%b '%y") for t in m.index[::step]],
        range=[-0.55, len(m) - 0.45] if not continuous else [-0.35, len(m) - 0.65],
    )
    f.update_yaxes(range=[0, 1.23 * m.max()], tickformat="~s")
    return f


def seasons(frame):
    f = base()
    agg = frame.groupby("season").cnt.sum()
    f.add_bar(
        x=[SEASONS[i] for i in agg.index],
        y=agg.to_numpy(),
        marker_color=[TEAL if y == agg.max() else MINT for y in agg],
        marker_cornerradius=6,
        width=0.57 if len(agg) > 1 else 0.25,
        text=[f"<b>{n:,}</b>" for n in agg],
        textposition="outside",
        cliponaxis=False,
        textfont={"size": 13, "color": INK},
        customdata=(agg / agg.sum() * 100).to_numpy(),
        hovertemplate="<b>%{x}</b><br>%{y:,} rentals<br>%{customdata:.1f}% of selection<extra></extra>",
    )
    f.update_yaxes(range=[0, agg.max() * 1.23], tickformat="~s", showticklabels=False)
    return f


def profiles(frame):
    f = base(224)
    for code, color in [(1, TEAL), (0, BLUE)]:
        g = frame[frame.workingday == code].groupby("hr").cnt.mean().reindex(range(24))
        if g.count() == 0:
            continue
        f.add_scatter(
            x=g.index,
            y=g.to_numpy(),
            mode="lines+markers",
            line={"color": color, "width": 2.8},
            marker_size=5,
            hovertemplate=f"<b>{DAY_TYPES[code]}</b><br>"
            + "%{x:02d}:00 · %{y:,.1f} rentals / hour<extra></extra>",
        )
    return hour_axis(f)


def hour_axis(f):
    ticks = [0, 4, 8, 12, 16, 20, 23]
    f.update_xaxes(tickvals=ticks, ticktext=[f"{i:02d}:00" for i in ticks], range=[-0.6, 23.6])
    return f


def predicted(values, hour, baseline=None):
    f = base(220)
    f.add_bar(
        x=np.arange(24),
        y=values,
        marker_color=[TEAL if h == hour else "#A4DAC5" for h in range(24)],
        marker_cornerradius=4,
        width=0.72,
        hovertemplate="<b>%{x:02d}:00</b><br>%{y:,.0f} estimated rentals<extra></extra>",
    )
    f.add_annotation(
        x=hour,
        y=values[hour],
        visible=baseline is None,
        text=f"<b>{values[hour]:,.0f}</b>",
        showarrow=False,
        font_color=INK,
        yshift=15,
    )
    top = values.max()
    if baseline is not None:
        top = max(top, baseline.max())
        f.add_scatter(
            x=np.arange(24),
            y=baseline,
            mode="lines+markers",
            marker_size=5,
            line={"color": BLUE, "width": 2.1, "dash": "dot"},
            hovertemplate="<b>%{x:02d}:00</b><br>Pinned · %{y:,.0f} rentals<extra></extra>",
        )
        f.update_layout(hovermode="x")
    f.update_yaxes(range=[0, max(1, top * 1.2)])
    return hour_axis(f)


def projection(hist, fc, plus, naive):
    f = base(267)
    dates = fc.Month
    last = hist.index[-1]
    mark = (dates.iloc[0] - last) / 2 + last
    accent = ORANGE if plus else BLUE
    f.add_vrect(
        x0=mark,
        x1=dates.iloc[-1] + pd.Timedelta(days=14),
        fillcolor="#f7f9fd",
        line_width=0,
        layer="below",
    )
    f.add_vline(x=mark, line_width=1.3, line_color="#99aca7", line_dash="dot")
    f.add_scatter(x=dates, y=fc.lower, mode="lines", line_width=0, hoverinfo="skip")
    f.add_scatter(
        x=dates,
        y=fc.upper,
        mode="lines",
        line_width=0,
        fill="tonexty",
        fillcolor="rgba(224,128,55,.19)" if plus else "rgba(68,112,213,.16)",
        hoverinfo="skip",
    )
    f.add_scatter(
        x=hist.index,
        y=hist.values,
        mode="lines+markers",
        line={"color": TEAL, "width": 2.8},
        marker_size=5,
        hovertemplate="<b>%{x|%b %Y}</b><br>Observed · %{y:,.0f}<extra></extra>",
    )
    if naive:
        f.add_scatter(
            x=dates,
            y=fc.Seasonal_Naive,
            line={"color": "#727a8c", "width": 2, "dash": "dot"},
            mode="lines+markers",
            marker_size=6,
            hovertemplate="<b>%{x|%b %Y}</b><br>Seasonal naïve · %{y:,.0f}<extra></extra>",
        )
    if plus:
        f.add_scatter(
            x=dates,
            y=fc.Holt_Winters,
            mode="lines+markers",
            line={"color": BLUE, "width": 2, "dash": "dot"},
            marker_size=6,
            hovertemplate="<b>%{x|%b %Y}</b><br>Baseline · %{y:,.0f}<extra></extra>",
        )
    f.add_scatter(
        x=dates,
        y=fc.active,
        mode="lines+markers",
        line={"color": accent, "width": 3, "dash": "dash"},
        marker={"size": 8, "line_width": 1.2, "line_color": "white"},
        customdata=fc[["lower", "upper", "Holt_Winters"]].values,
        hovertemplate="<b>%{x|%b %Y}</b><br>"
        + ("+10% demand" if plus else "Baseline")
        + " · %{y:,.0f}<br>Range · %{customdata[0]:,.0f} – %{customdata[1]:,.0f}"
        + ("<br>Baseline · %{customdata[2]:,.0f}" if plus else "")
        + "<extra></extra>",
    )
    f.update_xaxes(
        type="date",
        tick0=hist.index[0],
        dtick="M4" if len(hist) > 12 else "M2",
        tickformat="%b\n%Y",
        range=[hist.index[0] - pd.Timedelta(days=13), dates.iloc[-1] + pd.Timedelta(days=14)],
    )
    f.update_yaxes(tickformat="~s", range=[0, 1.09 * max(hist.max(), fc.upper.max())])
    return f
