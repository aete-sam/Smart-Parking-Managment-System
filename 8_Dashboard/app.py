"""Smart Parking dashboard: replays the PKLot test days with the project's saved predictions.

Run:  python -m streamlit run app.py
Needs dashboard_data.db, made by Module5_Dashboard_Data.ipynb, in the same folder.
"""
import math
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DB = Path(__file__).with_name("dashboard_data.db")
ARRIVE_IN = [15, 30, 60]
BUSY = 10                                  # 10 or fewer free slots counts as busy, as in the recommendation notebook
FREE_COLOR, TAKEN_COLOR, PICK_COLOR = "#2e9e5b", "#d64545", "#f2b705"
LINE_COLOR, FORECAST_COLOR, MUTED = "#2a78d6", "#eb6834", "#8a8984"

st.set_page_config(page_title="Smart Parking Dashboard", page_icon="🅿️", layout="wide")

if not DB.exists():
    st.title("Smart Parking dashboard")
    st.error("dashboard_data.db wasn't found.")
    st.markdown("Run `Module5_Dashboard_Data.ipynb` in Colab, download `dashboard_data.db`, and put it in the same folder as `app.py`.")
    st.stop()


def query(sql, params=()):
    with sqlite3.connect(DB) as con:
        return pd.read_sql_query(sql, con, params=params)


@st.cache_data
def lots():
    return query("SELECT lot, capacity FROM lots ORDER BY lot").set_index("lot")["capacity"]


@st.cache_data
def days(lot):
    return list(pd.to_datetime(sorted(query("SELECT DISTINCT date FROM slot_state WHERE lot = ?", (lot,))["date"])))


@st.cache_data
def day_data(lot, date):
    d = str(pd.Timestamp(date))
    state = query("SELECT * FROM slot_state WHERE lot = ? AND date = ?", (lot, d))
    readings = query("SELECT time, space_id, occupied FROM readings WHERE lot = ? AND date = ?", (lot, d))
    positions = query("SELECT space_id, x, y FROM positions WHERE lot = ? AND date = ?", (lot, d))
    forecasts = query("SELECT f.* FROM forecasts f WHERE f.lot = ? AND substr(f.time, 1, 10) = ?", (lot, d[:10]))
    sessions = query("SELECT * FROM sessions WHERE lot = ? AND date = ?", (lot, d))
    for df, cols in ((state, ["time"]), (readings, ["time"]), (forecasts, ["time"]), (sessions, ["start", "end"])):
        for c in cols:
            df[c] = pd.to_datetime(df[c])
    state["minutes_left"] = pd.to_numeric(state["minutes_left"], errors="coerce")
    return state, readings, positions, forecasts, sessions


def hhmm(minutes):
    minutes = int(round(minutes))
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


# ------------------------------------------------------------------ sidebar
capacity_of = lots()
with st.sidebar:
    st.header("Replay")
    lot = st.selectbox("Car park", list(capacity_of.index))
    day = st.selectbox("Test day", days(lot), format_func=lambda d: d.strftime("%a %d %b %Y"))
    state, readings, positions, forecasts, sessions = day_data(lot, day)
    times = list(pd.to_datetime(sorted(state["time"].unique())))
    now = st.select_slider("Time", options=times, value=times[min(len(times) - 1, len(times) // 3)],
                           format_func=lambda t: pd.Timestamp(t).strftime("%H:%M"))
    now = pd.Timestamp(now)
    arrives_in = st.radio("Driver arrives in", ARRIVE_IN, format_func=lambda m: f"{m} minutes", horizontal=True)
    show_actual = st.toggle("Show what actually happened", value=False,
                            help="Reveals later readings, so you can compare the predictions with what happened.")
    fee_rate = st.number_input("Example fee (PKR per hour)", min_value=0, max_value=5000, value=100, step=10,
                               help="An example rate for the demo. PKLot was recorded in Brazil.")
    st.caption("This replays a **recorded test day**. The models didn't train on these days, and each prediction "
               "only uses readings up to the selected time.")

capacity = int(capacity_of[lot])
now_state = state[state["time"] == now].merge(positions, on="space_id", how="left")
n_free = int((now_state["occupied"] == 0).sum())
n_seen = len(now_state)

st.title("Smart Parking")
st.caption(f"{lot} · {now:%A %d %B %Y, %H:%M} · replay of a recorded test day")

tab_live, tab_sessions, tab_camera, tab_about = st.tabs(
    ["Live monitor", "Sessions and fees", "CNN Parking Camera", "About the models"]
)

# ------------------------------------------------------------------ live monitor
with tab_live:
    cols = st.columns(5)
    cols[0].metric("Occupied", f"{n_seen - n_free} / {capacity}")
    cols[1].metric("Free now", n_free, help=f"{n_seen} of {capacity} slots were labelled in this image.")
    f_now = forecasts[forecasts["time"] == now].set_index("minutes_ahead")
    for col, m in zip(cols[2:], ARRIVE_IN):
        if m in f_now.index:
            row = f_now.loc[m]
            predicted = capacity * (1 - row["predicted_rate"])
            actual = None if pd.isna(row["actual_rate"]) else capacity * (1 - row["actual_rate"])
            col.metric(f"Free in {m} min", f"{predicted:.0f}",
                       delta=(f"actual {actual:.0f}" if show_actual and actual is not None else None), delta_color="off",
                       help=f"Forecast by {row['model']}. Its average error on the test days was about "
                            f"{ {15: '1.5', 30: '2.4', 60: '3.6'}[m] } slots.")
        else:
            col.metric(f"Free in {m} min", "—", help="Not enough readings yet. The forecast needs the last 30 minutes.")

    left, right = st.columns([3, 2], gap="large")
    chance_col = f"chance_{arrives_in}"
    ranked = now_state.sort_values([chance_col, "space_id"], ascending=[False, True]).reset_index(drop=True)
    top = ranked.head(3)

    with right:
        st.subheader(f"Best slots for a driver arriving in {arrives_in} minutes")
        situation = "The lot is full." if n_free == 0 else (f"Busy: only {n_free} slots are free." if n_free <= BUSY
                                                            else f"{n_free} slots are free.")
        st.write(situation)
        table = pd.DataFrame({
            "Slot": top["space_id"].astype(int),
            "Now": top["occupied"].map({0: "Free", 1: "Occupied"}),
            "For": top["elapsed_min"].map(hhmm),
            "Chance free on arrival": (100 * top[chance_col]).round(0).astype(int).astype(str) + "%",
        })
        if show_actual:
            table["Free on arrival?"] = top[f"free_on_arrival_{arrives_in}"].map({1.0: "Yes", 0.0: "No"}).fillna("Unknown")
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("Chances for occupied slots come from the time-to-vacancy model, and for free slots from the "
                   "\"still free\" model. In the simulation, this was only a few points better than simple rules, "
                   "and the slots it chose were often further away.")
        if st.button("Save this recommendation", type="primary"):
            best = top.iloc[0]
            with sqlite3.connect(DB) as con:
                con.execute("INSERT INTO recommendation_log VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (datetime.now().isoformat(timespec="seconds"), lot, str(now), arrives_in, int(best["space_id"]),
                             "Free" if best["occupied"] == 0 else "Occupied", float(best[chance_col])))
            st.success(f"Saved: slot {int(best['space_id'])} for {now:%H:%M}.")
        log = query("SELECT request_time AS 'Request time', lot AS 'Car park', arrives_in AS 'Arrives in (min)', "
                    "space_id AS Slot, status_now AS 'Status then', ROUND(chance * 100) || '%' AS Chance "
                    "FROM recommendation_log ORDER BY rowid DESC LIMIT 5")
        if len(log):
            st.caption("Recently saved recommendations (stored in SQLite)")
            st.dataframe(log, hide_index=True, width="stretch")

    with left:
        st.subheader("Slot map")
        fig = go.Figure()
        for occupied, name, color, symbol in ((0, "Free", FREE_COLOR, "circle"), (1, "Occupied", TAKEN_COLOR, "square")):
            g = now_state[now_state["occupied"] == occupied]
            hover = []
            for r in g.to_dict("records"):
                text = (f"Slot {int(r['space_id'])}<br>{name} for {hhmm(r['elapsed_min'])}"
                        f"<br>Chance free in {arrives_in} min: {100 * r[chance_col]:.0f}%")
                if occupied and pd.notna(r["minutes_left"]):
                    text += "<br>Estimated minutes left: " + ("120 or more" if r["minutes_left"] >= 119.5 else f"{r['minutes_left']:.0f}")
                if show_actual:
                    text += "<br>Free on arrival: " + {1.0: "yes", 0.0: "no"}.get(r[f"free_on_arrival_{arrives_in}"], "unknown")
                hover.append(text)
            fig.add_trace(go.Scatter(x=g["x"], y=g["y"], mode="markers", name=name, hovertext=hover, hoverinfo="text",
                                     marker=dict(size=13, color=color, symbol=symbol, line=dict(width=1.5, color="white"))))
        fig.add_trace(go.Scatter(x=top["x"], y=top["y"], mode="markers+text", name="Recommended (1–3)",
                                 text=[str(i) for i in range(1, len(top) + 1)], textposition="top center",
                                 textfont=dict(size=14), hoverinfo="skip",
                                 marker=dict(size=24, color="rgba(0,0,0,0)", symbol="star", line=dict(width=3, color=PICK_COLOR))))
        fig.update_yaxes(autorange="reversed", visible=False, scaleanchor="x")
        fig.update_xaxes(visible=False)
        span_x = max(positions["x"].max() - positions["x"].min(), 1)
        span_y = positions["y"].max() - positions["y"].min()
        map_height = int(min(520, max(280, 620 * span_y / span_x + 120)))       # follows the car park's shape
        fig.update_layout(height=map_height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.05),
                          plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
        st.caption("Positions are slot centres in the camera image, so distances are only approximate.")

    st.subheader("Free slots during the day")
    per_image = readings.groupby("time")["occupied"].mean().mul(capacity).rsub(capacity).rename("free").reset_index()
    seen = per_image[per_image["time"] <= now]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=seen["time"], y=seen["free"], mode="lines", name="Free slots so far", line=dict(color=LINE_COLOR)))
    if show_actual:
        later = per_image[per_image["time"] >= now]
        fig.add_trace(go.Scatter(x=later["time"], y=later["free"], mode="lines", name="What happened next",
                                 line=dict(color=MUTED, dash="dot")))
    if len(f_now):
        points = f_now.reset_index()
        fig.add_trace(go.Scatter(x=[now + pd.Timedelta(minutes=int(m)) for m in points["minutes_ahead"]],
                                 y=capacity * (1 - points["predicted_rate"]), mode="markers+text", name="Forecast",
                                 text=[f"{m} min" for m in points["minutes_ahead"]], textposition="top center",
                                 marker=dict(size=11, color=FORECAST_COLOR, symbol="diamond")))
    fig.add_vline(x=now, line_width=1, line_dash="dash", line_color=MUTED)
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Free slots",
                      yaxis_range=[0, capacity * 1.05], legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ sessions and fees
with tab_sessions:
    st.subheader("Parking sessions that ended by this time")
    done = sessions[(sessions["end"] <= now) & (sessions["right_censored"] == 0)]
    exact = done[done["left_censored"] == 0].copy()
    exact["fee"] = exact["duration_min"].map(lambda m: max(1, math.ceil(m / 60)) * fee_rate)
    still = int((now_state["occupied"] == 1).sum())
    c = st.columns(4)
    c[0].metric("Sessions ended", len(exact))
    c[1].metric("Fees (example)", f"PKR {exact['fee'].sum():,.0f}")
    c[2].metric("Average stay", hhmm(exact["duration_min"].mean()) if len(exact) else "—")
    c[3].metric("Cars parked now", still)
    table = exact.sort_values("end", ascending=False).assign(
        Slot=lambda d: d["space_id"].astype(int), Start=lambda d: d["start"].dt.strftime("%H:%M"),
        End=lambda d: d["end"].dt.strftime("%H:%M"), Stay=lambda d: d["duration_min"].map(hhmm),
        **{"Fee (PKR)": lambda d: d["fee"].astype(int)})[["Slot", "Start", "End", "Stay", "Fee (PKR)"]]
    st.dataframe(table, hide_index=True, width="stretch", height=360)
    unknown = len(done) - len(exact)
    note = (f" {unknown} session{' was' if unknown == 1 else 's were'} already in progress when recording started, "
            "so the start time is unknown and no fee is shown." if unknown else "")
    st.caption(f"Each started hour is charged at the example rate of PKR {fee_rate}.{note} "
               "Sessions come from images about 5 minutes apart, so times are approximate.")

# ------------------------------------------------------------------ CNN parking camera
with tab_camera:
    st.subheader("CNN-Based Parking Occupancy Detection")
    st.info(
        "Recorded demonstration from a different parking camera and dataset. "
        "These predictions are not live and do not feed the recommendation model."
    )

    # Paths are relative to app.py so the repository can run from any working directory.
    cnn_dir = Path(__file__).resolve().parent.parent / "9_CNN_Occupancy_Detection"
    video_path = cnn_dir / "parking_adapted_full_h264.mp4"
    counts_path = cnn_dir / "parking_adapted_counts.csv"
    events_path = cnn_dir / "parking_adapted_events.csv"
    slots_path = cnn_dir / "parking_slots.json"

    if video_path.is_file():
        st.video(str(video_path))
    else:
        st.warning(f"Recorded CNN video not found: {video_path}")

    if counts_path.is_file():
        video_counts = pd.read_csv(counts_path)
        required_columns = {"Time_Seconds", "Occupied", "Available"}
        if required_columns.issubset(video_counts.columns) and not video_counts.empty:
            video_counts = video_counts.sort_values("Time_Seconds").reset_index(drop=True)
            last_row = video_counts.iloc[-1]
            total_slots = int(last_row["Occupied"] + last_row["Available"])
            m1, m2, m3 = st.columns(3)
            m1.metric("Monitored slots", total_slots)
            m2.metric("Occupied (end of recording)", int(last_row["Occupied"]))
            m3.metric("Vacant (end of recording)", int(last_row["Available"]))
            st.caption(
                "These metrics represent the end of the recording, not the live video player's position."
            )

            st.subheader("Occupancy at a selected recording time")
            selected_t = st.slider(
                "Recording timestamp (seconds)",
                min_value=float(video_counts["Time_Seconds"].min()),
                max_value=float(video_counts["Time_Seconds"].max()),
                value=float(video_counts["Time_Seconds"].max()),
                step=0.5,
                key="cnn_recording_timestamp",
                help="Select a timestamp manually. This slider is not synchronized with video playback.",
            )
            selected_idx = (video_counts["Time_Seconds"] - selected_t).abs().idxmin()
            selected_row = video_counts.loc[selected_idx]
            st.write(
                f"At {selected_row['Time_Seconds']:.1f} s: "
                f"{int(selected_row['Occupied'])} occupied, "
                f"{int(selected_row['Available'])} vacant."
            )
            st.subheader("Predicted occupancy over time")
            st.line_chart(
                video_counts.set_index("Time_Seconds")[["Occupied", "Available"]]
            )
        else:
            st.warning("CNN counts CSV is empty or missing required columns.")
    else:
        st.warning(f"CNN occupancy counts not found: {counts_path}")

    if events_path.is_file():
        video_events = pd.read_csv(events_path)
        st.subheader("Model-detected occupancy transitions")
        st.caption(
            "These are sustained changes in the model's predictions; "
            "they have not all been visually verified as actual car movements."
        )
        st.dataframe(video_events, hide_index=True, use_container_width=True)
    else:
        st.caption("Event log not available in the CNN folder.")

    with st.expander("CNN module and integration limitations"):
        st.markdown(
            """
- The custom CNN was trained from scratch on PKLot; a separate copy was fine-tuned for this recorded camera.
- The model classifies 69 predefined parking-space crops; slot coordinates are manually configured.
- Camera movement, lighting and viewpoint changes can affect predictions.
- The recommendation dashboard and this CNN video currently use **different datasets and parking facilities**.
- Future real-time integration requires a shared facility/slot ID scheme and timestamped live occupancy data.
            """
        )
        if slots_path.is_file():
            st.caption("Parking-slot configuration available: parking_slots.json")

# ------------------------------------------------------------------ about
with tab_about:
    st.subheader("What the dashboard shows")
    st.markdown("""
- **Occupancy forecast:** Random Forest, predicting the change in occupancy 15, 30 and 60 minutes ahead. Its test error was
  32–51% lower than assuming the lot stays the same.
- **Chance that a slot will be free:** XGBoost models. For occupied slots, they were 2.1–2.8% better than a simple
  baseline on the test days. For free slots, they were 18–29% better.
- **Recommended slot:** the slot with the highest chance of being free on arrival. In a simulation on busy test days,
  it found a free slot 1.7–4.9 percentage points more often than the best simple rule. At 30 minutes, the difference
  could be due to chance. Its slots were often further from the driver's destination.
""")
    st.markdown("""
**Limitations**
- This is a replay of recorded days, not a live camera feed. The simulation's drivers aren't real.
- Images are about 5 minutes apart, so short changes can be missed.
- PKLot has only a few test days per car park, so the results are uncertain.
- The models don't know about holidays or events.
""")
    st.markdown("""
**CNN demonstration (separate dataset)**
- The CNN Parking Camera tab shows a recorded 69-space surveillance video analyzed by the custom CNN.
- Camera-adapted predictions and occupancy counts are not the same observations used by the recommendation system.
- A future deployed version could connect live CNN occupancy to recommendations through a shared slot database.
""")
    st.subheader("Checks")
    st.caption("When the data was prepared, the predictions were checked against the test results in the project notebooks.")
    st.dataframe(query("SELECT * FROM checks"), hide_index=True, width="stretch")
