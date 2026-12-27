"""Small, presentation-only components. Navigation and inputs are native widgets."""

from base64 import b64encode
from html import escape

import streamlit as st

from demand import ROOT
from plots import CONF

ASSETS = ROOT / "assets"
PATHS = {
    "rides": '<circle cx="5.5" cy="16" r="4"/><circle cx="18.5" cy="16" r="4"/><path d="m5.5 16 4-8H16l-4 8H5.5M12 16 8 5M6 5h4m9 11L15 4h3"/>',
    "time": '<circle cx="12" cy="12" r="9"/><path d="M12 6v6l4 3"/>',
    "trend": '<path d="M2 17 9 10l4 4 8-9m-6 0h6v6"/>',
    "calendar": '<rect x="3" y="5" width="18" height="16" rx="3"/><path d="M8 3v4m8-4v4M3 10h18M8 15h2m4 0h2"/>',
    "bars": '<path d="M4 20V9m6 11V4m6 16v-7m5 7H2"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
    "pin": '<path d="M19 10c0 5-7 11-7 11S5 15 5 10a7 7 0 0 1 14 0Z"/><circle cx="12" cy="10" r="2.5"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-9v.5"/>',
}


def svg(name, size=17, color="#317560"):
    markup = make_icon(name, size).replace("currentColor", color)
    code = b64encode(markup.encode()).decode()
    return f'<img width="{size}" height="{size}" alt="" src="data:image/svg+xml;base64,{code}">'


def make_icon(name, size):
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{PATHS[name]}</svg>'


def img(name):
    enc = b64encode((ASSETS / name).read_bytes()).decode()
    return f'<img alt="" src="data:image/svg+xml;base64,{enc}">'


def header():
    st.html("<style>" + (ASSETS / "style.css").read_text(encoding="utf-8") + "</style>")
    with st.container(key="top"):
        l, c, r = st.columns([1, 2.55, 1], vertical_alignment="center")
        l.html(f'<div class="brand">{img("logo.svg")}<div>Ride<em>Scope</em></div></div>')
        names = {
            "Overview": ":material/dashboard: Overview",
            "Prediction": ":material/query_stats: Prediction",
            "Projection": ":material/show_chart: Projection",
        }
        with c:
            page = st.radio(
                "Page",
                list(names),
                horizontal=True,
                key="nav",
                width="stretch",
                label_visibility="collapsed",
                format_func=names.get,
            )
        r.html('<div class="course"><div>CSC4600</div><span>Group 08</span></div>')
    title, detail = {
        "Overview": ("Demand overview", "Explore rental patterns across the network from 2011 to 2012."),
        "Prediction": (
            "Hourly prediction",
            "Estimate rentals for one hour and see the full 24-hour profile.",
        ),
        "Projection": ("Monthly projection", "Compare demand scenarios for January to June 2013."),
    }[page]
    st.html(
        f'<div class="banner">{img("skyline.svg")}<div class="tag">{svg("pin", 15, "#d6f699")} Capital Bikeshare &nbsp; / &nbsp; Washington, DC</div><h1>{title}</h1><div class="desc">{detail}</div></div>'
    )
    return page


def stats(items):
    colors = {"green": "#097955", "blue": "#496cc9", "orange": "#af6616", "purple": "#7752b7"}
    body = ""
    for color, (title, value, hint, icon) in zip(["green", "blue", "orange", "purple"], items):
        body += f'<div class="stat"><div class="ico {color}">{svg(icon, 19, colors[color])}</div><div class="name">{title}</div><div class="num">{value}</div><div class="hint">{hint}</div></div>'
    st.html('<div class="statgrid">' + body + "</div>")


def title(name, sub="", badge=""):
    suffix = f'<div class="pill">{badge}</div>' if badge else ""
    line = f'<div class="subtitle">{sub}</div>' if sub else ""
    st.html(
        f'<div><div class="titleRow"><div class="heading" role="heading" aria-level="2">{name}</div>{suffix}</div>{line}</div>'
    )


def note(text, amber=False):
    st.html(
        f'<div class="memo {"amber" if amber else ""}">{svg("info", 17, "#a46012" if amber else "#316449")}<div>{text}</div></div>'
    )


def legend(keys):
    items = "".join(
        f'<span><i class="{style}" style="{"border-color" if style else "background"}:{color}"></i>{name}</span>'
        for name, color, style in keys
    )
    st.html(f'<div class="legend">{items}</div>')


def table(columns, rows, hot=None, up=False):
    head = "".join(f'<th scope="col">{escape(str(col))}</th>' for col in columns)
    color = "up" if up else "hot"
    body = "".join(
        "<tr>"
        + "".join(
            f'<td class="{color if idx == hot else ""}">{escape(str(x))}</td>'
            for idx, x in enumerate(row)
        )
        + "</tr>"
        for row in rows
    )
    st.html(
        f'<div class="scrolltable"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
    )


def chart(fig, key):
    st.plotly_chart(fig, key=key, theme=None, width="stretch", config=CONF)


def download(frame, filename, text):
    st.download_button(
        text,
        frame.to_csv(index=False, float_format="%.6f").encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
    )


def footer():
    st.html(
        '<div class="foot"><span>RideScope &nbsp; / &nbsp; CSC4600 Data Mining &nbsp; · &nbsp; Group 08</span><span>Source &nbsp; <a href="https://doi.org/10.24432/C5W894" target="_blank" rel="noopener">UCI Bike Sharing ↗</a> &nbsp; · &nbsp; Historical case study</span></div>'
    )
