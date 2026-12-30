from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from airguard.data import make_demo_data, validate_readings
from airguard.detector import SCORE_THRESHOLD, analyze_readings
from airguard.evaluation import evaluate_labeled_results

st.set_page_config(page_title="Air Quality Guard", page_icon="🌫️", layout="wide")
st.title("Air Quality Guard")
st.caption("Context-aware monitoring to help separate suspicious sensor readings from broader pollution events.")

with st.sidebar:
    st.header("Data and detection")
    source = st.radio("Readings", ["Built-in demo", "Upload CSV"])
    history_window = st.slider("History window (readings)", min_value=4, max_value=36, value=12)
    threshold = st.slider("Anomaly threshold", min_value=2.0, max_value=8.0, value=float(SCORE_THRESHOLD), step=0.5)
    st.markdown(
        "CSV columns: `timestamp`, `station_id`, `latitude`, `longitude`, "
        "`pm25`, `temperature`, `humidity`."
    )

try:
    if source == "Upload CSV":
        upload = st.sidebar.file_uploader("Choose readings CSV", type=["csv"])
        if upload is None:
            st.info("Upload a CSV to start, or switch to the built-in demo.")
            st.stop()
        readings = validate_readings(pd.read_csv(upload))
    else:
        readings = make_demo_data()
    results = analyze_readings(readings, window=history_window, threshold=threshold)
except (ValueError, pd.errors.ParserError) as error:
    st.error(str(error))
    st.stop()

anomaly_count = int(results["is_anomaly"].sum())
col1, col2, col3, col4 = st.columns(4)
col1.metric("Readings", f"{len(results):,}")
col2.metric("Stations", results["station_id"].nunique())
col3.metric("Flagged readings", anomaly_count)
col4.metric("Likely sensor faults", int((results["assessment"] == "Likely sensor fault").sum()))

st.subheader("PM2.5 readings over time")
figure = px.line(
    results,
    x="timestamp",
    y="pm25",
    color="station_id",
    markers=True,
    hover_data=["assessment", "anomaly_score"],
    labels={"pm25": "PM2.5 (µg/m³)", "timestamp": "Time", "station_id": "Station"},
)
flagged = results[results["is_anomaly"]]
if not flagged.empty:
    figure.add_scatter(
        x=flagged["timestamp"],
        y=flagged["pm25"],
        mode="markers",
        name="Flagged",
        marker={"symbol": "x", "size": 11, "color": "#d62728"},
        hovertext=flagged["assessment"],
        hovertemplate="%{hovertext}<extra></extra>",
    )
st.plotly_chart(figure, use_container_width=True)

st.subheader("Flagged readings")
if flagged.empty:
    st.success("No readings crossed the selected anomaly threshold.")
else:
    columns = ["timestamp", "station_id", "pm25", "assessment", "confidence", "temporal_score", "peer_score"]
    st.dataframe(
        flagged.sort_values("anomaly_score", ascending=False)[columns],
        use_container_width=True,
        hide_index=True,
    )

if "event_type" in results.columns:
    metrics = evaluate_labeled_results(results)
    st.subheader("Demo-data evaluation")
    st.caption("Labels exist only for the built-in synthetic demo. They are not ground truth for uploaded data.")
    metric_cols = st.columns(3)
    metric_cols[0].metric("Precision", f"{metrics['precision']:.2f}")
    metric_cols[1].metric("Recall", f"{metrics['recall']:.2f}")
    metric_cols[2].metric("F1", f"{metrics['f1']:.2f}")

with st.expander("How to interpret results"):
    st.markdown(
        "- **Likely sensor fault:** reading is unusual for its own station and differs from peers.\n"
        "- **Possible shared pollution event:** reading is unusual for its station, while peer stations also rise.\n"
        "- **Unusual vs nearby stations:** differs from peers without a strong historical spike.\n\n"
        "These are triage signals, not definitive diagnoses. Sparse station coverage can make a genuine "
        "localized event indistinguishable from a sensor problem. The detector uses robust rolling "
        "medians/MAD and same-time station consensus; weather columns are retained for extension but "
        "are not yet used by this baseline."
    )
