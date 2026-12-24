"""Smart Parking dashboard: replays the PKLot test days with the project's saved predictions.

Run:  python -m streamlit run app.py
Needs dashboard_data.db, made by Module5_Dashboard_Data.ipynb, in the same folder.
The design comes from Stitch: colours and fonts are in .streamlit/config.toml and style.css.
"""
import math
import sqlite3
from datetime import datetime
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from slot_map import slot_map

HERE = Path(__file__).resolve().parent
DB = HERE / "dashboard_data.db"
CNN_DIR = HERE.parent / "9_CNN_Occupancy_Detection"
PAGES = ["Live Monitor", "Sessions and Fees", "CNN Parking Camera", "About the Models"]
LIVE, SESSIONS, CAMERA, ABOUT = PAGES
ARRIVE_IN = [15, 30, 60]
BUSY = 10                                  # 10 or fewer free slots counts as busy, as in the recommendation notebook
LIME, GREEN, AMBER, TEXT, MUTED, LINE = "#C8F000", "#4DE082", "#EEC200", "#E3E3DD", "#B8BCA4", "#383B35"

st.set_page_config(page_title="Smart Parking Dashboard", page_icon="🅿️", layout="wide")
st.html(HERE / "style.css")


# ------------------------------------------------------------------ data
def query(sql, params=()):
    with sqlite3.connect(DB) as con:
        return pd.read_sql_query(sql, con, params=params)


@st.cache_data
def lots():
    return query("SELECT lot, capacity FROM lots ORDER BY lot").set_index("lot")["capacity"]


@st.cache_data
def slot_ids(lot):
    return [int(i) for i in query("SELECT DISTINCT space_id FROM positions WHERE lot = ? ORDER BY space_id", (lot,))["space_id"]]


@st.cache_data
def days(lot):
    return list(pd.to_datetime(sorted(query("SELECT DISTINCT date FROM slot_state WHERE lot = ?", (lot,))["date"])))


@st.cache_data
def day_data(lot, date):
    d = str(pd.Timestamp(date))
    state = query("SELECT * FROM slot_state WHERE lot = ? AND date = ?", (lot, d))
    readings = query("SELECT time, space_id, occupied FROM readings WHERE lot = ? AND date = ?", (lot, d))
    forecasts = query("SELECT f.* FROM forecasts f WHERE f.lot = ? AND substr(f.time, 1, 10) = ?", (lot, d[:10]))
    sessions = query("SELECT * FROM sessions WHERE lot = ? AND date = ?", (lot, d))
    for df, cols in ((state, ["time"]), (readings, ["time"]), (forecasts, ["time"]), (sessions, ["start", "end"])):
        for c in cols:
            df[c] = pd.to_datetime(df[c])
    state["minutes_left"] = pd.to_numeric(state["minutes_left"], errors="coerce")
    return state, readings, forecasts, sessions


@st.cache_data
def checks():
    return query("SELECT * FROM checks")


# ------------------------------------------------------------------ small pieces of the design
def hhmm(minutes):
    minutes = int(round(minutes))
    return f"{minutes // 60}h {minutes % 60:02d}m" if minutes >= 60 else f"{minutes} min"


def percent(p):
    return "<1%" if 0 < p < 0.01 else ">99%" if 0.99 < p < 1 else f"{100 * p:.0f}%"


def odds_color(p):
    return "green" if p >= 0.5 else "amber"


def mono(text, css=""):
    return f'<span class="mono {css}">{text}</span>'


def icon(name, css=""):
    return f'<span class="ico {css}" aria-hidden="true">{name}</span>'


def pill(text, css=""):
    return f'<span class="pill {css}">{text}</span>'


def metric(label, value, note, css="", card=""):
    return (f'<div class="metric {card}"><div class="label">{label}</div><div class="value {css}">{value}</div>'
            f'<div class="note">{note}</div></div>')


def grid(items, columns, css=""):
    st.html(f'<div class="grid g{columns} {css}">{"".join(items)}</div>')


def page_head(title, text="", badge="", aside=""):
    text = f"<p>{text}</p>" if text else ""
    aside = f"<p>{aside}</p>" if aside else ""
    st.html(f'<div class="page-head"><div><div class="title-row"><h1>{title}</h1>{badge}</div>{text}</div>{aside}</div>')


def card_head(title, text="", aside="", badge=""):
    text = f"<p>{text}</p>" if text else ""
    return (f'<div class="card-head"><div><div class="title-row"><h2>{title}</h2>{badge}</div>{text}</div>'
            f'<div>{aside}</div></div>')


def notice(icon_name, title, text, css="", icon_css=""):
    title = f"<h2>{title}</h2>" if title else ""
    return f'<div class="notice {css}">{icon(icon_name, icon_css)}<div>{title}<p>{text}</p></div></div>'


def empty(icon_name, title, text, css=""):
    st.html(f'<div class="empty {css}">{icon(icon_name)}<h2>{title}</h2><p>{text}</p></div>')


def table(columns, rows, css="", right=()):
    "An HTML table. Each cell is (text, css class)."
    head = "".join(f'<th scope="col" class="{"right" if i in right else ""}">{c}</th>' for i, c in enumerate(columns))
    body = "".join("<tr>" + "".join(f'<td class="{c} {"right" if i in right else ""}">{t}</td>' for i, (t, c) in enumerate(r))
                   + "</tr>" for r in rows)
    return f'<table class="t {css}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def show_chart(fig, height, key, **yaxis):
    axis = dict(gridcolor=LINE, zeroline=False, tickfont=dict(family="Source Code Pro, monospace", size=11, color=MUTED))
    fig.update_layout(height=height, margin=dict(l=34, r=12, t=8, b=26), showlegend=False, hovermode="x unified",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Lato, sans-serif", color=TEXT),
                      hoverlabel=dict(bgcolor="#292B27", bordercolor=LINE, font=dict(family="Lato, sans-serif", color=TEXT)))
    fig.update_xaxes(**{**axis, "showgrid": False})
    fig.update_yaxes(**axis, **yaxis)
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displayModeBar": False})


# ------------------------------------------------------------------ what's selected
def keep(key, options, default):
    "Keep a control's value when its page isn't showing, and replace it if it's no longer one of the options."
    value = st.session_state.get(key, default)
    st.session_state[key] = value if options is None or value in options else default


def pick_slot():
    if st.session_state["slot_map"].clicked is not None:
        st.session_state["picked"] = (st.session_state["lot"], int(st.session_state["slot_map"].clicked))


def top_bar(chip_icon, chip, where, when):
    with st.container(key="topbar", horizontal=True, vertical_alignment="center"):
        st.html(f'<div class="brand"><span class="logo">{icon("local_parking")}</span><div><div class="name">Smart Parking</div>'
                '<div class="sub">ML Occupancy &amp; Slot System</div></div></div>', width="content")
        st.segmented_control("Page", PAGES, key="page", required=True, bind="query-params", label_visibility="collapsed",
                             width="content")
        st.html(f'<div class="context"><span class="chip">{icon(chip_icon)}{chip}</span><div class="where">'
                f'<div class="lot">{where}</div><div class="when mono">{when}</div></div></div>', width="content")


if st.session_state.get("page") not in PAGES and "page" not in st.query_params:
    st.session_state["page"] = LIVE
page = st.session_state.get("page") or st.query_params.get("page")
page = page if page in PAGES else LIVE

if not DB.exists():
    st.session_state["page"] = page
    top_bar("history", "Replay of a recorded day", "No data", "—")
    empty("database_off", "Database not found",
          f'{mono("dashboard_data.db")} wasn\'t found. Run {mono("Module5_Dashboard_Data.ipynb")} in Colab, download the database, '
          f'and put it in the same folder as {mono("app.py")}.', "bad")
    st.stop()

capacity_of = lots()
keep("lot", list(capacity_of.index), capacity_of.index[0])
lot = st.session_state["lot"]
keep("day", days(lot), days(lot)[0])
day = st.session_state["day"]
state, readings, forecasts, sessions = day_data(lot, day)
times = list(pd.to_datetime(sorted(state["time"].unique())))
if "now" in st.session_state:              # a new day: stay as close as possible to the same time of day
    clock = st.session_state["now"] - st.session_state["now"].normalize()
    nearest = min(times, key=lambda t: abs((t - t.normalize()) - clock))
else:
    nearest = times[min(len(times) - 1, len(times) // 3)]
keep("now", times, nearest)
keep("arrives", ARRIVE_IN, ARRIVE_IN[0])
keep("show_actual", None, False)
keep("fee_rate", None, 100)

now = pd.Timestamp(st.session_state["now"])
arrives_in = st.session_state["arrives"]
show_actual = st.session_state["show_actual"]
fee_rate = st.session_state["fee_rate"]
capacity = int(capacity_of[lot])
now_state = state[state["time"] == now]
n_free = int((now_state["occupied"] == 0).sum())
n_seen = len(now_state)
clock_now = mono(f"{now:%H:%M}")


# ------------------------------------------------------------------ top bar and replay controls
if page == CAMERA:
    top_bar("videocam", "Recorded camera demo", "Separate car park", "Not the replayed day")
else:
    top_bar("history", "Replay of a recorded day", lot, f"{now:%d %b %Y} · {now:%H:%M}")


def replay_controls(live):
    with st.container(key="controls"):
        cols = st.columns([3, 2.2, 3.4, 2.6, 1.8] if live else [3, 2.2, 3.4, 2], gap="medium", vertical_alignment="bottom")
        cols[0].selectbox("Car park", list(capacity_of.index), key="lot", format_func=lambda x: f"{x} ({capacity_of[x]} slots)")
        cols[1].selectbox("Recorded day", days(lot), key="day", format_func=lambda d: d.strftime("%a, %d %b %Y"))
        cols[2].select_slider("Replay time", times, key="now", format_func=lambda t: pd.Timestamp(t).strftime("%H:%M"))
        if live:
            cols[3].segmented_control("Driver arrives in", ARRIVE_IN, key="arrives", required=True, width="stretch",
                                      format_func=lambda m: f"{m} min")
        cols[-1].number_input("Example fee (PKR/hr)", min_value=0, max_value=5000, step=10, key="fee_rate",
                              help="An example rate for the demo. PKLot was recorded in Brazil.")
        if live:
            with st.container(key="controls_more", horizontal=True, vertical_alignment="center"):
                st.toggle("Show what actually happened", key="show_actual",
                          help="Reveals later readings, so you can compare the predictions with what happened.")
                st.html(f'<span class="cutoff">{icon("info")}<span>Predictions only use readings up to '
                        f'<strong>{clock_now}</strong>. The models didn\'t train on these days.</span></span>', width="content")


# ------------------------------------------------------------------ live monitor
def live_page():
    f_now = forecasts[forecasts["time"] == now].set_index("minutes_ahead")
    chance_col, actual_col = f"chance_{arrives_in}", f"free_on_arrival_{arrives_in}"
    ranked = now_state.sort_values([chance_col, "space_id"], ascending=[False, True]).reset_index(drop=True)
    top = ranked.head(3)

    status = (("Full", "bad") if n_free == 0 else ("Busy", "warn") if n_free <= BUSY else ("Slots free", "ok"))
    unlabelled = f" {capacity - n_seen} had no reading." if n_seen < capacity else ""
    page_head(LIVE, badge=f'<span class="pill big {status[1]}" role="status"><span class="dot"></span>{status[0]}</span>',
              aside=f"{n_free} of {capacity} slots are free at {clock_now}.{unlabelled}")

    if f_now.empty:
        st.html(notice("hourglass_empty", "Not enough readings yet for a forecast",
                       "The forecast needs the last 30 minutes of readings. The slot map and recommendations still work.", "warn"))

    cards = [metric("Occupied / Total", f"{n_seen - n_free} / {capacity}", f"{100 * (n_seen - n_free) / n_seen:.0f}% occupied"),
             metric("Free now", n_free, f"Observed at {clock_now}", "green")]
    for m in ARRIVE_IN:
        if m in f_now.index:
            row = f_now.loc[m]
            note = "RF forecast"
            if show_actual:
                note = "Actual: " + (mono("unknown") if pd.isna(row["actual_rate"])
                                     else mono(f"{capacity * (1 - row['actual_rate']):.0f} slots"))
            cards.append(metric(f"Free in {m} min", f"{capacity * (1 - row['predicted_rate']):.0f}", note, "amber"))
        else:
            cards.append(metric(f"Free in {m} min", "—", "Not enough readings yet", "muted"))
    grid(cards, 5)

    with st.container(key="split"):
        left, right = st.columns([7, 5], gap="medium")
        with left.container(key="split_left"):
            map_and_details(top, chance_col, actual_col)
        with right.container(key="split_right"):
            recommendations(top, chance_col, actual_col)
            day_chart(f_now)
            saved_recommendations()


def map_and_details(top, chance_col, actual_col):
    by_slot = {int(r["space_id"]): r for r in now_state.to_dict("records")}
    rank = {int(s): i for i, s in enumerate(top["space_id"], 1)}
    picked_lot, picked = st.session_state.get("picked", (None, None))
    selected = picked if picked_lot == lot else int(top["space_id"].iloc[0])

    tiles = {}
    for i in slot_ids(lot):
        r = by_slot.get(i)
        if r is None:
            tiles[i] = {"status": "none", "rank": None, "tip": f"Slot {i}: no reading at this time"}
        else:
            tiles[i] = {"status": "occ" if r["occupied"] else "free", "rank": rank.get(i),
                        "tip": f"Slot {i}: {'occupied' if r['occupied'] else 'free'} for {hhmm(r['elapsed_min'])}, "
                               f"{percent(r[chance_col])} chance of being free in {arrives_in} min"
                               + (f", recommended #{rank[i]}" if i in rank else "")}

    with st.container(key="card_map"):
        legend = ('<div class="legend"><span><i class="free"></i>Free</span><span><i class="occ"></i>Occupied</span>'
                  '<span><i class="pick"></i>Recommended</span><span><i class="sel"></i>Selected</span></div>')
        st.html(card_head("Interactive Slot Map", "Click any slot to see how long it's been free or occupied, and its chance of "
                                                  "being free on arrival.", legend))
        slot_map(lot, tiles, selected, pick_slot)
        st.html('<p class="fine">Rows follow the camera image. The map isn\'t to scale.</p>')

    r = by_slot.get(selected)
    with st.container(key="card_details"):
        badge = pill("No reading") if r is None else pill("Occupied", "bad") if r["occupied"] else pill("Free", "ok")
        arrival = now + pd.Timedelta(minutes=arrives_in)
        st.html(card_head(f"Slot {selected} Details", badge=badge,
                          aside=mono(f"Arrival in {arrives_in} min ({arrival:%H:%M})", "muted")))
        if r is None:
            st.html('<div class="empty flat"><p>This slot wasn\'t labelled in the image at this time.</p></div>')
            return
        left_min = "—"
        if r["occupied"] and pd.notna(r["minutes_left"]):
            left_min = "120 or more" if r["minutes_left"] >= 119.5 else f"~{r['minutes_left']:.0f} min"
        facts = [("Time in status", hhmm(r["elapsed_min"]), "", ""),
                 ("Chance free on arrival", percent(r[chance_col]), odds_color(r[chance_col]), ""),
                 ("Est. minutes left", left_min, "", "")]
        if show_actual:
            facts.append(("Actually free on arrival", {1.0: "Yes", 0.0: "No"}.get(r[actual_col], "Unknown"), "", "actual"))
        st.html('<div class="facts">' + "".join(f'<div class="fact {box}"><span class="label">{label}</span>{mono(value, css)}</div>'
                                                for label, value, css, box in facts) + "</div>")


def recommendations(top, chance_col, actual_col):
    with st.container(key="card_recs"):
        st.html(card_head("Top 3 Recommended Slots", f"Ranked by the chance of being free in {arrives_in} minutes (XGBoost)."))
        if n_free == 0:
            st.html(notice("block", "", "The lot is full. These occupied slots are the most likely to free up, but in the "
                                        "simulation this rarely worked when a lot was full.", "warn small"))
        items = []
        for i, r in enumerate(top.to_dict("records"), 1):
            outcome = ""
            if show_actual:
                text, css = {1.0: ("Was free", "ok"), 0.0: ("Wasn't free", "bad")}.get(r[actual_col], ("Unknown", ""))
                outcome = f"<div>{pill(text, css)}</div>"
            place = mono("#" + str(i), "rank")
            items.append(f'<div class="rec">{place}<div class="who"><b>Slot {int(r["space_id"])}</b>'
                         f'<span>{"Occupied" if r["occupied"] else "Free"} for {hhmm(r["elapsed_min"])}</span></div>'
                         f'<div class="odds">{mono(percent(r[chance_col]) + " chance", odds_color(r[chance_col]))}{outcome}</div></div>')
        st.html(f'<div class="recs">{"".join(items)}</div>')
        if st.button("Save this recommendation", type="primary", icon=":material/bookmark_add:"):
            best = top.iloc[0]
            with sqlite3.connect(DB) as con:
                con.execute("INSERT INTO recommendation_log VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (datetime.now().isoformat(timespec="seconds"), lot, str(now), arrives_in, int(best["space_id"]),
                             "Free" if best["occupied"] == 0 else "Occupied", float(best[chance_col])))
            st.toast(f"Saved slot {int(best['space_id'])} for {now:%H:%M}.", icon=":material/check_circle:")
        st.html('<p class="fine">In a simulation, this was only a few points better than simple rules, and its slots were often '
                'further away.</p>')


def day_chart(f_now):
    with st.container(key="card_day"):
        legend = '<div class="legend"><span><i class="ln"></i>Readings</span><span><i class="dot"></i>Forecast</span>'
        if show_actual:
            legend += '<span><i class="dash"></i>What happened next</span>'
        st.html(card_head("Free Slots During the Day", aside=legend + "</div>"))
        per_image = readings.groupby("time")["occupied"].mean().mul(capacity).rsub(capacity).rename("free").reset_index()
        seen = per_image[per_image["time"] <= now]
        fig = go.Figure()
        fig.add_vline(x=now, line_width=1.5, line_dash="dot", line_color=TEXT)
        if show_actual:
            later = per_image[per_image["time"] >= now]
            fig.add_trace(go.Scatter(x=later["time"], y=later["free"], mode="lines", name="What happened next",
                                     line=dict(color=LIME, dash="dash", width=2), hovertemplate="%{y:.0f}"))
        fig.add_trace(go.Scatter(x=seen["time"], y=seen["free"], mode="lines", name="Free slots",
                                 line=dict(color=GREEN, width=2.5), hovertemplate="%{y:.0f}"))
        fig.add_trace(go.Scatter(x=seen["time"].tail(1), y=seen["free"].tail(1), mode="markers", hoverinfo="skip",
                                 marker=dict(size=9, color=GREEN)))
        if len(f_now):
            points = f_now.reset_index()
            fig.add_trace(go.Scatter(x=[now + pd.Timedelta(minutes=int(m)) for m in points["minutes_ahead"]],
                                     y=capacity * (1 - points["predicted_rate"]), mode="markers", name="Forecast",
                                     marker=dict(size=9, color=AMBER), hovertemplate="%{y:.0f}"))
        fig.update_xaxes(range=[per_image["time"].min(), max(per_image["time"].max(), now + pd.Timedelta(minutes=65))],
                         tickformat="%H:%M", hoverformat="%H:%M", nticks=6)
        show_chart(fig, 230, "day_chart", range=[0, capacity * 1.05], nticks=5)


def saved_recommendations():
    log = query("SELECT *, COUNT(*) OVER () AS total FROM recommendation_log ORDER BY rowid DESC LIMIT 5")
    with st.container(key="card_saved"):
        total = int(log["total"].iloc[0]) if len(log) else 0
        st.html(card_head("Recently Saved Recommendations", aside=pill(mono(total))))
        if not total:
            st.html('<div class="empty flat"><p>No saved recommendations yet. Click "Save this recommendation" to add the top slot.'
                    '</p></div>')
            return
        rows = []
        for r in log.to_dict("records"):
            asked = pd.Timestamp(r["request_time"])
            rows.append([(f"{asked:%d %b %H:%M}", "mono"), (escape(r["lot"]), ""),
                         (f"{asked + pd.Timedelta(minutes=r['arrives_in']):%H:%M}", "mono"), (r["space_id"], "mono"),
                         (escape(r["status_now"]), ""), (percent(r["chance"]), f"mono {odds_color(r['chance'])}")])
        st.html(f'<div class="scroll boxed">'
                f'{table(["Requested", "Car park", "Arrival", "Slot", "Status then", "Chance"], rows, "tight")}</div>')


# ------------------------------------------------------------------ sessions and fees
def sessions_page():
    page_head(SESSIONS, f"Parking sessions that ended by <strong>{clock_now}</strong>. Images are about 5 minutes apart, so times "
                        "are approximate.")
    done = sessions[(sessions["end"] <= now) & (sessions["right_censored"] == 0)].sort_values("end", ascending=False)
    known = done[done["left_censored"] == 0]
    fees = known["duration_min"].map(lambda m: max(1, math.ceil(m / 60)) * fee_rate)
    unknown = len(done) - len(known)
    rate = mono(f"PKR {fee_rate}/hr")
    grid([metric("Sessions ended", len(done), f"{len(known)} with a known start time"),
          metric("Total example fees", f"PKR {fees.sum():,.0f}", f"At {rate}", "green"),
          metric("Average stay", hhmm(known["duration_min"].mean()) if len(known) else "—", "Sessions with a known start time"),
          metric("Cars parked now", n_seen - n_free, f"Occupied slots at {clock_now}", "lime")], 4)
    grid([notice("payments", "Example hourly billing rule",
                 f"Each started hour is charged at the example rate (<strong>{rate}</strong>). For example, a 1h 15m stay counts as "
                 "2 started hours.", icon_css="lime"),
          notice("help", "Unknown start time sessions",
                 "Cars that were already parked when recording began, or resumed after a gap, have an unknown start time. "
                 f"They have no fee. There {'is' if unknown == 1 else 'are'} {unknown or 'none'} in this list.", icon_css="amber")], 2, "stack")
    if done.empty:
        empty("event_busy", "No completed sessions yet", f"No cars have left by {clock_now}. Move the replay time forward to see "
                                                         "completed sessions and example fees.")
        return
    rows = []
    for r in done.assign(fee=fees).to_dict("records"):
        no_start = bool(r["left_censored"])
        rows.append([(int(r["space_id"]), "mono"), ("Unknown" if no_start else f"{r['start']:%H:%M}", "mono muted"),
                     (f"{r['end']:%H:%M}", "mono muted"), ("Unknown" if no_start else hhmm(r["duration_min"]), "mono"),
                     ("No fee", "mono muted") if no_start else (f"PKR {int(r['fee']):,}", "mono green")])
    st.html('<div class="card flush">' + card_head("Completed Sessions", aside=mono(f"{len(done)} sessions, latest first", "muted"))
            + f'<div class="scroll tall">{table(["Slot", "Start time", "End time", "Length of stay", "Fee (PKR)"], rows, "caps", (4,))}'
            '</div></div>')


# ------------------------------------------------------------------ CNN parking camera
def camera_page():
    video_path = CNN_DIR / "parking_adapted_full_h264.mp4"
    counts_path = CNN_DIR / "parking_adapted_counts.csv"
    events_path = CNN_DIR / "parking_adapted_events.csv"
    page_head(CAMERA, "A custom CNN labels each parking slot in a recorded video as occupied or vacant.")
    st.html(notice("videocam_off", "Recorded demo from a different car park",
                   "This video comes from a separate camera and dataset. It isn't a live feed, and it isn't connected to the Live "
                   "Monitor's slot recommendations.", "warn"))

    counts = pd.read_csv(counts_path) if counts_path.is_file() else pd.DataFrame()
    if not {"Time_Seconds", "Occupied", "Available"}.issubset(counts.columns) or counts.empty:
        counts = pd.DataFrame()
    missing = [mono(p.name) for p, ok in ((video_path, video_path.is_file()), (counts_path, len(counts))) if not ok]
    if missing:
        empty("broken_image", "Video or camera data not found",
              f"{' and '.join(missing)} couldn't be read from the {mono(CNN_DIR.name)} folder.", "bad")
    if len(counts):
        counts = counts.sort_values("Time_Seconds").reset_index(drop=True)
        last = counts.iloc[-1]
        occupied, vacant = int(last["Occupied"]), int(last["Available"])
        total = occupied + vacant
        grid([metric("Monitored slots", total, "Slot positions set by hand"),
              metric("Occupied (end of recording)", occupied, f"{100 * occupied / total:.1f}% of slots", "lime"),
              metric("Vacant (end of recording)", vacant, f"{100 * vacant / total:.1f}% of slots", "green")], 3)

    with st.container(key="split"):
        left, right = st.columns([7, 5], gap="medium")
        chosen = None
        with left.container(key="split_left"):
            if video_path.is_file() or len(counts):
                with st.container(key="card_video"):
                    st.html(card_head("Camera Feed &amp; Detected Slot Status", aside='<div class="legend"><span><i class="vfree"></i>'
                                      'Vacant</span><span><i class="vocc"></i>Occupied</span></div>'))
                    video_place = st.container()
                    if len(counts):
                        chosen = scrubber(counts)
                    if video_path.is_file():
                        video_place.video(str(video_path), start_time=int(chosen["Time_Seconds"]) if chosen is not None else 0)
        with right.container(key="split_right"):
            if len(counts):
                camera_chart(counts, chosen)
            camera_events(events_path)

    with st.expander("CNN Model Limitations"):
        st.markdown("""
- The custom CNN was trained from scratch on PKLot; a separate copy was fine-tuned for this recorded camera.
- The model classifies 69 predefined parking-slot crops; slot coordinates are manually configured.
- Camera movement, lighting and viewpoint changes can affect predictions.
- The recommendation dashboard and this CNN video currently use **different datasets and car parks**.
- Future real-time integration requires a shared car park and slot ID scheme, and timestamped live occupancy data.
""")


def scrubber(counts):
    "The timestamp slider. Returns the counts at the chosen moment."
    first, final = float(counts["Time_Seconds"].min()), float(counts["Time_Seconds"].max())
    with st.container(key="scrub"):
        head = st.container()
        t = st.slider("Recording timestamp (seconds)", first, final, first, 0.5, format="%.1f s", key="cnn_recording_timestamp",
                      label_visibility="collapsed")
        row = counts.loc[(counts["Time_Seconds"] - t).abs().idxmin()]
        moment = mono("{:.1f} s".format(row["Time_Seconds"]))
        head.html(f'<div class="moments"><div><div class="fine"><b>Recording timestamp</b></div>{moment}</div><div class="counts">'
                  f'<span class="count">Occupied: {mono(int(row["Occupied"]), "lime")}</span>'
                  f'<span class="count">Vacant: {mono(int(row["Available"]), "green")}</span></div></div>')
        st.html('<p class="fine">Moving the slider also moves the video to that second. Playing the video doesn\'t move the slider.</p>')
    return row


def camera_chart(counts, chosen):
    with st.container(key="card_camera_chart"):
        st.html(card_head("Occupied &amp; Vacant Over Time", aside='<div class="legend"><span><i class="ln lime"></i>Occupied</span>'
                          '<span><i class="ln"></i>Vacant</span></div>'))
        fig = go.Figure()
        if chosen is not None:
            fig.add_vline(x=chosen["Time_Seconds"], line_width=1.5, line_dash="dot", line_color=TEXT)
        for column, name, color in (("Occupied", "Occupied", LIME), ("Available", "Vacant", GREEN)):
            fig.add_trace(go.Scatter(x=counts["Time_Seconds"], y=counts[column], mode="lines", name=name,
                                     line=dict(color=color, width=2.5), hovertemplate="%{y}"))
        fig.update_xaxes(ticksuffix=" s", nticks=7)
        show_chart(fig, 210, "camera_chart", range=[0, int((counts["Occupied"] + counts["Available"]).max()) * 1.03], nticks=5)


def camera_events(path):
    if not path.is_file():
        empty("list_alt", "No event log", f"{mono(path.name)} isn't in the CNN folder.")
        return
    status = {0: "Vacant", 1: "Occupied"}
    rows = [[(f"{r['Time_Seconds']:.1f} s", "mono"), (escape(str(r["Slot_ID"])), "mono"),
             (f"{status.get(r['Previous_Status'], '?')} → {status.get(r['New_Status'], '?')}", ""), (escape(str(r["Event"])), "muted")]
            for r in pd.read_csv(path).to_dict("records")]
    st.html('<div class="card flush">' + card_head("Detected Occupancy Changes", "Changes in the model's predictions. Not all of them "
                                                   "were checked against the video.")
            + f'<div class="scroll">{table(["Time", "Slot", "Change", "Event"], rows, "caps")}</div></div>')


# ------------------------------------------------------------------ about the models
def about_page():
    page_head(ABOUT, "How the forecasts, slot chances, recommendations and camera detection work, and how well they did on the test "
                     "days.")

    def model_card(title, badge, css, text):
        return f'<div class="card">{card_head(title, aside=pill(badge, css))}<p class="text">{text}</p></div>'

    grid([model_card("Occupancy Forecast Model", "Random Forest", "warn",
                     "Three Random Forest models predict how occupancy will change <strong>15, 30 and 60 minutes ahead</strong>. They "
                     "use recent occupancy and its trend, the usual occupancy at that time of day, the day of the week, the weather "
                     "and the car park."),
          model_card("Slot Availability Models", "XGBoost", "ok",
                     "XGBoost models estimate the <strong>chance that each slot will be free on arrival</strong>. Occupied slots use "
                     "the time-to-vacancy models, and free slots use a \"still free\" model. On the test days, they were 2.1–2.8% and "
                     "18–29% better than simple baselines."),
          model_card("Slot Recommendation", "Top 3 ranking", "",
                     "Slots are ranked by their chance of being free on arrival. In a simulation on busy test days, the top slot was "
                     "free 1.7–4.9 percentage points more often than with the best simple rule. At 30 minutes, the difference could "
                     "be due to chance. Its slots were often further from the destination."),
          model_card("CNN Slot Detection", "Computer vision", "",
                     "A custom CNN labels 69 slots in a recorded video as <span class='mono green'>Vacant</span> or "
                     "<span class='mono lime'>Occupied</span>. The video is from a separate car park, and its results aren't used by "
                     "the recommendations. A future version could connect them through a shared slot database.")], 2, "stack")

    df = checks()
    found = df.set_index("check")["this notebook"]
    mae = [found[f"PKLot {m} min, test MAE (slots)"] for m in ARRIVE_IN]
    hits = [found[f"Recommendation, {m} min, busy hit rate (%)"] for m in ARRIVE_IN]
    st.html(f'<div class="card">{card_head("Model Results Summary", "Scores on the PKLot test days. MAE is the average error in slots.")}'
            '<div class="grid g4" style="margin-top:16px">' + "".join([
                metric("RF 15-min MAE", f"{mae[0]:.2f} slots", mono("“Same as now”: 2.26"), "green", "inset"),
                metric("RF 30 / 60-min MAE", f"{mae[1]:.2f} / {mae[2]:.2f}", mono("“Same as now”: 4.04 / 7.26"), "green", "inset"),
                metric("Busy hit rate, 15 min", f"{hits[0]:.1f}%", mono("Best simple rule: 35.2%"), "amber", "inset"),
                metric("Busy hit rate, 30 / 60 min", f"{hits[1]:.1f}% / {hits[2]:.1f}%", mono("Best simple rule: 28.5% / 23.8%"), "amber",
                       "inset")]) + "</div></div>")

    limits = [("Replay only:", "These are recorded days, not a live camera feed. The simulation's drivers aren't real."),
              ("Gaps between images:", "Images are about 5 minutes apart, so short changes can be missed."),
              ("Few test days:", "PKLot has only a few test days per car park, so the results are uncertain."),
              ("No events:", "The models don't know about holidays or events."),
              ("Separate camera demo:", "The CNN video uses a different dataset and doesn't feed the recommendations."),
              ("Example fees:", "PKR fees are only for illustration. Sessions with an unknown start time have no fee.")]
    same = [math.isclose(a, b, rel_tol=1e-9) for a, b in zip(df["this notebook"], df["original notebook"])]
    rows = [[(escape(c), ""), (f"{b:.4f}", "mono"), (f"{a:.4f}", "mono"), (pill("Match", "ok") if ok else pill("Different", "bad"), "")]
            for c, a, b, ok in zip(df["check"], df["this notebook"], df["original notebook"], same)]
    with st.container(key="split"):
        left, right = st.columns([5, 7], gap="medium")
        left.html(f'<div class="card">{card_head("System Limitations")}<ul>'
                  + "".join(f"<li><strong>{a}</strong> {b}</li>" for a, b in limits) + "</ul></div>")
        right.html('<div class="card flush">' + card_head("Dashboard vs. Original Notebook Checks",
                                                          aside=pill(f"{sum(same)} / {len(same)} match", "ok" if all(same) else "bad"))
                   + f'<div class="scroll">{table(["Check", "Notebook", "Dashboard", "Result"], rows, "caps", (3,))}</div></div>')


if page in (LIVE, SESSIONS):
    replay_controls(page == LIVE)
{LIVE: live_page, SESSIONS: sessions_page, CAMERA: camera_page, ABOUT: about_page}[page]()
