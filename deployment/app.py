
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
# CLASSIFICATION THRESHOLD
# ============================================================

# Current operating threshold based on the project's
# threshold analysis.
#
# Threshold analysis evaluated 0.40, 0.50 and 0.70.
# The current deployment uses 0.50 as the operating threshold.
#
# This threshold is a business decision-support parameter
# and is not claimed to be universally optimal.

CLASSIFICATION_THRESHOLD = 0.50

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
    **Classification Threshold:** 0.50
    """
)

# ============================================================
# THRESHOLD EXPLANATION
# ============================================================

with st.expander("Understanding the Classification Threshold"):

    st.write(
        """
        The current operating classification threshold is **0.50**.

        The model first calculates the probability that the engine
        requires maintenance.

        - If the maintenance probability is **greater than or equal
          to 0.50**, the engine is classified as **Requires Maintenance**.
        - If the maintenance probability is **below 0.50**, the engine
          is classified as **Normal Operation**.

        The threshold is an operating decision and is not necessarily
        the universally optimal threshold for every maintenance
        environment.
        """
    )

    st.write(
        """
        The project evaluated thresholds of 0.40, 0.50 and 0.70.
        The appropriate operating threshold should ultimately consider
        missed maintenance-required engines, unnecessary inspections,
        engine criticality, operational risk, technician capacity and
        the consequences of equipment downtime.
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

    # --------------------------------------------------------
    # GENERATE PREDICTED PROBABILITIES
    # --------------------------------------------------------

    probabilities = model.predict_proba(input_data)[0]

    normal_probability = probabilities[0]
    maintenance_probability = probabilities[1]

    # --------------------------------------------------------
    # APPLY EXPLICIT CLASSIFICATION THRESHOLD
    # --------------------------------------------------------

    prediction = (
        1
        if maintenance_probability >= CLASSIFICATION_THRESHOLD
        else 0
    )

    st.subheader("Prediction Result")

    # --------------------------------------------------------
    # DISPLAY THRESHOLD AND PROBABILITY
    # --------------------------------------------------------

    st.metric(
        "Probability of Requiring Maintenance",
        f"{maintenance_probability:.1%}"
    )

    st.metric(
        "Classification Threshold",
        f"{CLASSIFICATION_THRESHOLD:.2f}"
    )

    # --------------------------------------------------------
    # NORMAL OPERATION
    # --------------------------------------------------------

    if prediction == 0:

        st.success("✅ NORMAL OPERATION")

        st.write(
            """
            The predicted probability of requiring maintenance is
            below the current classification threshold.
            """
        )

        st.metric(
            "Probability of Normal Operation",
            f"{normal_probability:.1%}"
        )

    # --------------------------------------------------------
    # MAINTENANCE REQUIRED
    # --------------------------------------------------------

    else:

        st.warning("⚠️ MAINTENANCE REQUIRED")

        st.write(
            """
            The predicted probability of requiring maintenance is
            at or above the current classification threshold.
            """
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

        The classification threshold is an operating parameter.
        Its final business suitability should be reviewed against
        maintenance costs, false alarms, missed failures, engine
        criticality and inspection capacity.
        """
    )

# ============================================================
# THRESHOLD ANALYSIS REFERENCE
# ============================================================

with st.expander("Threshold Analysis — Project Reference"):

    threshold_data = pd.DataFrame(
        {
            "Threshold": [0.40, 0.50, 0.70],
            "Precision": ["65.97%", "69.20%", "81.13%"],
            "Recall": ["95.25%", "84.37%", "47.83%"],
            "Miss Rate": ["4.75%", "15.63%", "52.17%"],
            "False Alarm Rate": [
                "83.80%",
                "64.06%",
                "18.98%"
            ]
        }
    )

    st.write(
        """
        The project evaluated three illustrative classification
        thresholds on the untouched test set. This analysis is a
        business decision-support exercise rather than a model
        reselection exercise.
        """
    )

    st.dataframe(
        threshold_data,
        use_container_width=True,
        hide_index=True
    )

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Engine Failure Prediction | Gradient Boosting | "
    "Predictive Maintenance Decision Support"
)
