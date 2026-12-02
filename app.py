import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from physics import simulate_rocket
from telemetry import extract_features
from models import train_models
from visualization import plot_trajectory, plot_feature_importance

st.set_page_config(page_title="Apogee Horizon", layout="wide")
st.title("Apogee Horizon")
st.caption("Synthetic vertical-flight simulator • Predictions use the first second of telemetry • Educational use")
# Initialize persistent memory in session state (DATA ONLY, NO MATPLOTLIB FIGURES)
if "flight_history" not in st.session_state:
    st.session_state.flight_history = []

apogee_predictor, anomaly_detector, feature_names = st.cache_resource(train_models)()

# Sidebar Controls
st.sidebar.header("Flight Controls")
thrust_val = st.sidebar.slider("Motor Thrust (N)", 20.0, 50.0, 35.0)
burn_val = st.sidebar.slider("Burn Time (s)", 0.5, 2.0, 1.5)
is_faulty = st.sidebar.checkbox("Simulate Anomaly", value=False)
run_sim = st.sidebar.button("Run Launch Simulation", type="primary")

# Execute launch simulation when button clicked (or default initial load)
if run_sim or len(st.session_state.flight_history) == 0:
    test_df, _ = simulate_rocket(thrust=thrust_val, burn_time=burn_val, anomaly=is_faulty)
    feats = extract_features(test_df)

    pred_apogee = float(apogee_predictor.predict(feats)[0])
    status = anomaly_detector.predict(feats)[0]
    actual_apogee = float(test_df['actual_apogee'].max())
    status_str = "NOMINAL" if status == 1 else "ANOMALY DETECTED"

    # Save ONLY data dicts (No Matplotlib objects in session_state)
    flight_record = {
        "flight_num": len(st.session_state.flight_history) + 1,
        "thrust": thrust_val,
        "burn_time": burn_val,
        "predicted_apogee": pred_apogee,
        "actual_apogee": actual_apogee,
        "status": status_str,
        "df": test_df
    }
    st.session_state.flight_history.append(flight_record)

current = st.session_state.flight_history[-1]

# =====================================================================
# RENDER STATIC TABS
# =====================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Live Launch Predictor",
    "🧠 Model Intelligence",
    "📋 Telemetry Data",
    "📜 Flight History Log"
])

# TAB 1: Live Flight Launch View
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted Apogee", f"{current['predicted_apogee']:.1f} m")
    c2.metric("Actual Peak", f"{current['actual_apogee']:.1f} m")
    c3.metric("Status", current['status'])

    fig = plot_trajectory(current["df"], current["predicted_apogee"])
    st.pyplot(fig)
    plt.close(fig)

# TAB 2: Model Feature Importance
with tab2:
    st.subheader("Model Feature Importance")
    fig = plot_feature_importance(apogee_predictor, feature_names)
    st.pyplot(fig)
    plt.close(fig)

# TAB 3: Telemetry Data
with tab3:
    st.subheader("Current Flight Telemetry Data")
    st.dataframe(current['df'], width="stretch")

# TAB 4: Flight History
with tab4:
    st.subheader("📜 Past Launch Sessions History")

    if st.button("Clear History"):
        st.session_state.flight_history = []
        st.rerun()

    if len(st.session_state.flight_history) > 0:
        summary_data = []
        for f in st.session_state.flight_history:
            summary_data.append({
                "Launch #": f["flight_num"],
                "Thrust (N)": f["thrust"],
                "Burn Time (s)": f["burn_time"],
                "Predicted Apogee (m)": f"{f['predicted_apogee']:.2f}",
                "Actual Apogee (m)": f"{f['actual_apogee']:.2f}",
                "Status": f["status"]
            })
        st.dataframe(pd.DataFrame(summary_data), width="stretch")

        st.divider()
        st.subheader("Revisit Past Flight Trajectories")

        flight_options = [f"Launch #{f['flight_num']} - {f['status']}" for f in st.session_state.flight_history]
        selected_flight_str = st.selectbox("Select a past flight to inspect:", flight_options)

        selected_index = int(selected_flight_str.split("#")[1].split(" ")[0]) - 1
        selected_flight = st.session_state.flight_history[selected_index]

        fig = plot_trajectory(selected_flight["df"], selected_flight["predicted_apogee"])
        st.pyplot(fig)
        plt.close(fig)
