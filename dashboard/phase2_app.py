import requests
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="FleetSense Phase 2", layout="wide")

st.title("FleetSense – Demand Forecasting Dashboard")
st.caption("Phase 2 | Seven-day hourly and four-hour shift forecasts")

# Check API
try:
    health = requests.get(f"{API_URL}/health", timeout=10).json()
    zones_data = requests.get(f"{API_URL}/zones", timeout=10).json()
except requests.RequestException:
    st.error("API is not running. Start it using: python -m uvicorn api.main:app")
    st.stop()

if health.get("status") != "healthy":
    st.error("Prediction API is not healthy.")
    st.stop()

# Status
c1, c2, c3 = st.columns(3)
c1.metric("API Status", "Healthy")
c2.metric("Available Zones", health.get("available_zones", 0))
c3.metric("Prediction Interval", "90%")

st.divider()

# Zone selection
zones = zones_data.get("zones", [])

if not zones:
    st.error("No zones received from API.")
    st.stop()

zone_options = {
    f'{z["zone_id"]} - {z["zone_name"]} ({z["borough"]})': z["zone_id"]
    for z in zones
}

selected_zone = st.selectbox(
    "Select pickup zone",
    list(zone_options.keys())
)

zone_id = zone_options[selected_zone]

forecast_start = st.text_input(
    "Forecast start date (YYYY-MM-DD)",
    value=health.get("default_forecast_start", "2026-01-01")
)

if st.button("Generate Forecast", type="primary"):
    try:
        with st.spinner("Generating forecast..."):
            response = requests.post(
                f"{API_URL}/forecast",
                json={
                    "zone_id": zone_id,
                    "forecast_start": forecast_start,
                    "holiday_dates": [],
                    "floating_holiday_dates": []
                },
                timeout=120
            )

        if response.status_code != 200:
            st.error(f"API Error: {response.text}")
            st.stop()

        result = response.json()

        hourly = pd.DataFrame(result["hourly_forecasts"])
        shifts = pd.DataFrame(result["four_hour_shift_forecasts"])


        st.session_state["hourly"] = hourly
        st.session_state["shifts"] = shifts
        st.session_state["result"] = result

    except requests.RequestException as e:
        st.error(f"Request failed: {e}")

# Display forecast
if "hourly" in st.session_state:
    hourly = st.session_state["hourly"]
    shifts = st.session_state["shifts"]

    st.subheader("Hourly Demand Forecast")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=hourly["timestamp"],
        y=hourly["predicted_trips"],
        mode="lines",
        name="Predicted Demand"
    ))

    if "lower_bound" in hourly.columns and "upper_bound" in hourly.columns:
        fig.add_trace(go.Scatter(
            x=hourly["timestamp"],
            y=hourly["upper_bound"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            name="Upper Bound"
        ))

        fig.add_trace(go.Scatter(
            x=hourly["timestamp"],
            y=hourly["lower_bound"],
            mode="lines",
            fill="tonexty",
            line=dict(width=0),
            name="90% Prediction Interval"
        ))

    if "seasonal_naive_prediction" in hourly.columns:
        fig.add_trace(go.Scatter(
            x=hourly["timestamp"],
            y=hourly["seasonal_naive_prediction"],
            mode="lines",
            name="Seasonal Naive Baseline"
        ))

    fig.update_layout(
        xaxis_title="Time",
        yaxis_title="Predicted Trips",
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Four-Hour Shift Forecast")
    st.dataframe(shifts, use_container_width=True)

    st.subheader("Hourly Forecast Data")
    st.dataframe(hourly, use_container_width=True)

    csv = hourly.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Hourly Forecast CSV",
        data=csv,
        file_name="fleetsense_hourly_forecast.csv",
        mime="text/csv"
    )

    st.success("Forecast generated successfully.")
