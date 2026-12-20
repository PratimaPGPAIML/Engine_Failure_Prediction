
import json
import os

import joblib
import pandas as pd
import streamlit as st


# ------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------

st.set_page_config(
    page_title="Engine Failure Prediction",
    page_icon="⚙️",
    layout="centered"
)


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "engine_condition_model.pkl"
)

METADATA_PATH = os.path.join(
    BASE_DIR,
    "model_metadata.json"
)


# ------------------------------------------------------------
# Load model and metadata
# ------------------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    with open(METADATA_PATH, "r") as f:
        return json.load(f)


model = load_model()
metadata = load_metadata()


# ------------------------------------------------------------
# Application title
# ------------------------------------------------------------

st.title("⚙️ Engine Failure Prediction")

st.write(
    "Enter the engine sensor readings below to estimate "
    "whether the engine may require maintenance."
)

st.info(
    "This application is a decision-support tool for "
    "inspection prioritisation. It does not replace "
    "engineering judgement or authorise maintenance automatically."
)


# ------------------------------------------------------------
# Sensor inputs
# ------------------------------------------------------------

st.subheader("Engine Sensor Readings")

col1, col2 = st.columns(2)

with col1:
    engine_rpm = st.number_input(
        "Engine rpm",
        min_value=0.0,
        value=800.0,
        step=10.0
    )

    lub_oil_pressure = st.number_input(
        "Lub oil pressure",
        min_value=0.0,
        value=3.2,
        step=0.1
    )

    fuel_pressure = st.number_input(
        "Fuel pressure",
        min_value=0.0,
        value=6.5,
        step=0.1
    )

with col2:
    coolant_pressure = st.number_input(
        "Coolant pressure",
        min_value=0.0,
        value=2.3,
        step=0.1
    )

    lub_oil_temp = st.number_input(
        "Lub oil temp",
        min_value=0.0,
        value=77.0,
        step=0.1
    )

    coolant_temp = st.number_input(
        "Coolant temp",
        min_value=0.0,
        value=78.0,
        step=0.1
    )


# ------------------------------------------------------------
# Classification threshold
# ------------------------------------------------------------

threshold = st.slider(
    "Classification threshold",
    min_value=0.10,
    max_value=0.90,
    value=float(
        metadata["classification_threshold"]
    ),
    step=0.05
)


# ------------------------------------------------------------
# Create input DataFrame
# ------------------------------------------------------------

input_data = pd.DataFrame([{
    "Engine rpm": engine_rpm,
    "Lub oil pressure": lub_oil_pressure,
    "Fuel pressure": fuel_pressure,
    "Coolant pressure": coolant_pressure,
    "lub oil temp": lub_oil_temp,
    "Coolant temp": coolant_temp
}])

expected_features = metadata["features"]

input_data = input_data[
    expected_features
]


# ------------------------------------------------------------
# Sensor-quality warnings
# ------------------------------------------------------------

sensor_warnings = []

if lub_oil_pressure < 0.5:
    sensor_warnings.append(
        "Lub oil pressure is below 0.5."
    )

if fuel_pressure < 0.5:
    sensor_warnings.append(
        "Fuel pressure is below 0.5."
    )

if coolant_pressure < 0.5:
    sensor_warnings.append(
        "Coolant pressure is below 0.5."
    )

if coolant_temp > 115:
    sensor_warnings.append(
        "Coolant temperature is above 115°C."
    )


if sensor_warnings:
    st.warning("Sensor-quality warning")

    for warning in sensor_warnings:
        st.write(f"- {warning}")


# ------------------------------------------------------------
# Prediction
# ------------------------------------------------------------

if st.button("Predict Engine Condition"):

    maintenance_probability = model.predict_proba(
        input_data
    )[0, 1]

    prediction = int(
        maintenance_probability >= threshold
    )

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Requires Maintenance")
    else:
        st.success("✅ Normal Operation")

    st.metric(
        "Maintenance Probability",
        f"{maintenance_probability:.1%}"
    )

    st.write(
        f"Classification threshold: {threshold:.2f}"
    )

    # --------------------------------------------------------
    # Decision-support guidance
    # --------------------------------------------------------

    st.subheader("Decision-Support Guidance")

    if prediction == 1:
        st.write(
            "Prioritise the engine for inspection and "
            "consider the sensor readings together with "
            "engineering and maintenance information."
        )
    else:
        st.write(
            "The model does not currently flag the engine "
            "for maintenance at the selected threshold. "
            "Continue normal monitoring and follow "
            "established maintenance procedures."
        )


# ------------------------------------------------------------
# Model information
# ------------------------------------------------------------

with st.expander("Model Information"):

    st.write(
        f"**Model:** {metadata['model_name']}"
    )

    st.write(
        "**Selection metric:** "
        f"{metadata['selection_metric']}"
    )

    st.write(
        "**Cross-validated weighted F1:** "
        f"{metadata['cross_validated_weighted_f1']:.3f}"
    )

    st.write(
        "**Default threshold:** "
        f"{metadata['classification_threshold']:.2f}"
    )
