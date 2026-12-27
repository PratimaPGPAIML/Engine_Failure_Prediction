
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Engine Failure Prediction",
    page_icon="⚙️",
    layout="centered"
)

# ============================================================
# TITLE AND INTRODUCTION
# ============================================================

st.title("⚙️ Engine Failure Prediction")

st.markdown(
    """
    This application uses a **Gradient Boosting Machine Learning model**
    to predict whether an engine is operating normally or may require
    maintenance.

    The model is intended to support **early warning and inspection
    prioritisation**.
    """
)

# ============================================================
# LOAD FINAL GRADIENT BOOSTING MODEL
# ============================================================

MODEL_PATH = Path(__file__).parent / "engine_condition_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# ============================================================
# VERIFY MODEL
# ============================================================

if type(model).__name__ != "GradientBoostingClassifier":
    st.error(
        "Deployment error: The application is not using "
        "the final Gradient Boosting model."
    )
    st.stop()

# ============================================================
# MODEL INFORMATION
# ============================================================

st.success("Final model loaded: Gradient Boosting")

st.markdown(
    """
    **Model:** Gradient Boosting  
    **Model Type:** GradientBoostingClassifier  
    **Selection Metric:** 3-fold Stratified Cross-Validated Weighted F1  
    **Cross-Validated Weighted F1:** 0.653026
    """
)

# ============================================================
# INPUT SECTION
# ============================================================

st.subheader("Enter Engine Sensor Readings")

st.write(
    "Enter the current sensor readings below to generate a prediction."
)

# ------------------------------------------------------------
# ENGINE RPM
# ------------------------------------------------------------

engine_rpm = st.number_input(
    "Engine rpm",
    min_value=0.0,
    value=1000.0,
    step=10.0
)

# ------------------------------------------------------------
# LUB OIL PRESSURE
# ------------------------------------------------------------

lub_oil_pressure = st.number_input(
    "Lub oil pressure",
    min_value=0.0,
    value=3.0,
    step=0.1
)

# ------------------------------------------------------------
# FUEL PRESSURE
# ------------------------------------------------------------

fuel_pressure = st.number_input(
    "Fuel pressure",
    min_value=0.0,
    value=6.0,
    step=0.1
)

# ------------------------------------------------------------
# COOLANT PRESSURE
# ------------------------------------------------------------

coolant_pressure = st.number_input(
    "Coolant pressure",
    min_value=0.0,
    value=2.0,
    step=0.1
)

# ------------------------------------------------------------
# LUB OIL TEMPERATURE
# ------------------------------------------------------------

lub_oil_temp = st.number_input(
    "Lub oil temp",
    min_value=0.0,
    value=75.0,
    step=0.1
)

# ------------------------------------------------------------
# COOLANT TEMPERATURE
# ------------------------------------------------------------

coolant_temp = st.number_input(
    "Coolant temp",
    min_value=0.0,
    value=80.0,
    step=0.1
)

# ============================================================
# CREATE INPUT DATAFRAME
# ============================================================

input_data = pd.DataFrame(
    {
        "Engine rpm": [engine_rpm],
        "Lub oil pressure": [lub_oil_pressure],
        "Fuel pressure": [fuel_pressure],
        "Coolant pressure": [coolant_pressure],
        "lub oil temp": [lub_oil_temp],
        "Coolant temp": [coolant_temp]
    }
)

# ============================================================
# DISPLAY INPUT VALUES
# ============================================================

with st.expander("View Entered Sensor Values"):
    st.dataframe(input_data, use_container_width=True)

# ============================================================
# PREDICTION
# ============================================================

if st.button("Predict Engine Condition", type="primary"):

    # Generate prediction
    prediction = model.predict(input_data)[0]

    # Generate probability
    probabilities = model.predict_proba(input_data)[0]

    maintenance_probability = probabilities[1]
    normal_probability = probabilities[0]

    st.subheader("Prediction Result")

    # --------------------------------------------------------
    # NORMAL OPERATION
    # --------------------------------------------------------

    if prediction == 0:

        st.success("✅ NORMAL OPERATION")

        st.write(
            f"The model predicts that the engine is currently "
            f"operating normally."
        )

        st.metric(
            "Probability of Normal Operation",
            f"{normal_probability:.1%}"
        )

        st.metric(
            "Probability of Requiring Maintenance",
            f"{maintenance_probability:.1%}"
        )

    # --------------------------------------------------------
    # MAINTENANCE REQUIRED
    # --------------------------------------------------------

    else:

        st.warning("⚠️ MAINTENANCE MAY BE REQUIRED")

        st.write(
            f"The model predicts that the engine may require "
            f"maintenance or further inspection."
        )

        st.metric(
            "Probability of Requiring Maintenance",
            f"{maintenance_probability:.1%}"
        )

        st.metric(
            "Probability of Normal Operation",
            f"{normal_probability:.1%}"
        )

    # --------------------------------------------------------
    # BUSINESS INTERPRETATION
    # --------------------------------------------------------

    st.info(
        """
        **Business interpretation:**  
        This prediction can be used to prioritise engines for
        inspection and early intervention. It should be combined
        with engineering judgement and other operational information
        before any maintenance decision is made.
        """
    )

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Engine Failure Prediction | Gradient Boosting | "
    "Predictive Maintenance Decision Support"
)
