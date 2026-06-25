# =====================================================
# GREENMIND DASHBOARD
# =====================================================

import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import plotly.graph_objects as go

from agent.advisor import analyze_building

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="GreenMind AI",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 GreenMind AI Energy Management System")
st.markdown(
    "AI-powered Building Energy Forecasting, "
    "Anomaly Detection and HVAC Advisory System"
)

# =====================================================
# SIDEBAR INPUTS
# =====================================================

st.sidebar.header("Building Inputs")

building_num = st.sidebar.number_input(
    "Building Number",
    min_value=1,
    value=1
)

temperature = st.sidebar.number_input(
    "Temperature (°C)",
    value=35.0
)

humidity = st.sidebar.number_input(
    "Humidity (%)",
    value=78.0
)

wind_speed = st.sidebar.number_input(
    "Wind Speed (m/s)",
    value=3.2
)

precipitation = st.sidebar.number_input(
    "Precipitation",
    value=0.0
)

sunshine_hrs = st.sidebar.number_input(
    "Sunshine Hours",
    value=8.5
)

day_of_week = st.sidebar.slider(
    "Day of Week",
    0,
    6,
    2
)

month = st.sidebar.slider(
    "Month",
    1,
    12,
    6
)

hour = st.sidebar.slider(
    "Hour",
    0,
    23,
    14
)

is_weekend = st.sidebar.selectbox(
    "Is Weekend",
    [0, 1]
)

previous_day_energy = st.sidebar.number_input(
    "Previous Day Energy (kWh)",
    value=520.0
)

actual_energy = st.sidebar.number_input(
    "Actual Energy (kWh)",
    value=850.0
)

# =====================================================
# RUN ANALYSIS
# =====================================================

if st.sidebar.button("Analyze Building"):

    input_features = {
        "building_num": building_num,
        "temperature": temperature,
        "humidity": humidity,
        "wind_speed": wind_speed,
        "precipitation": precipitation,
        "sunshine_hrs": sunshine_hrs,
        "day_of_week": day_of_week,
        "month": month,
        "hour": hour,
        "is_weekend": is_weekend,
        "previous_day_energy": previous_day_energy
    }

    result = analyze_building(
        input_features,
        actual_energy
    )

    # -------------------------------------------------
    # ERROR
    # -------------------------------------------------

    if "error" in result:
        st.error(result["error"])
        st.stop()

    # -------------------------------------------------
    # OVERVIEW METRICS
    # -------------------------------------------------

    st.header("📊 Energy Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Predicted Energy",
        f"{result['predicted_energy']} kWh"
    )

    c2.metric(
        "Actual Energy",
        f"{result['actual_energy']} kWh"
    )

    c3.metric(
        "Difference",
        f"{result['difference']} kWh"
    )

    c4.metric(
        "Deviation",
        f"{result['percentage']} %"
    )

    # -------------------------------------------------
    # SEVERITY
    # -------------------------------------------------

    st.header("🚨 Anomaly Status")

    severity = result["severity"]

    if severity == "Normal":
        st.success("🟢 Normal")

    elif severity == "Warning":
        st.warning("🟡 Warning")

    else:
        st.error("🔴 Critical")

    st.write(
        f"**Reason:** "
        f"{result['anomaly_reason']}"
    )

    # -------------------------------------------------
    # ACTUAL VS PREDICTED CHART
    # -------------------------------------------------

    st.header("📈 Actual vs Predicted")

    fig = go.Figure()

    fig.add_bar(
        x=["Predicted"],
        y=[result["predicted_energy"]],
        name="Predicted"
    )

    fig.add_bar(
        x=["Actual"],
        y=[result["actual_energy"]],
        name="Actual"
    )

    fig.update_layout(
        title="Energy Consumption Comparison",
        yaxis_title="Energy (kWh)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # -------------------------------------------------
    # ADVISOR
    # -------------------------------------------------

    st.header("🤖 AI HVAC Advisor")

    if result["recommendations"]:

        st.markdown(
            result["recommendations"]
        )

    else:

        st.info(
            "No recommendations generated. "
            "Building operation appears normal."
        )

    # -------------------------------------------------
    # RAW REPORT
    # -------------------------------------------------

    with st.expander("View Full Report"):

        st.json(result)

# =====================================================
# DEFAULT MESSAGE
# =====================================================

else:

    st.info(
        "Enter building parameters in the sidebar "
        "and click 'Analyze Building'."
    )