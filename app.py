from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).parent


@st.cache_resource
def load_files():
    model = joblib.load(BASE_DIR / "KNN_heart.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    columns = joblib.load(BASE_DIR / "columns.pkl")
    return model, scaler, columns


model, scaler, model_columns = load_files()


st.title("Heart Disease Prediction")

age = st.number_input("Age", 1, 120, 40)

sex = st.selectbox(
    "Sex",
    ["M", "F"],
    format_func=lambda x: "Male" if x == "M" else "Female"
)

chest_pain = st.selectbox(
    "Chest Pain Type",
    ["TA", "ATA", "NAP", "ASY"],
    format_func=lambda x: {
        "TA": "Typical Angina",
        "ATA": "Atypical Angina",
        "NAP": "Non-Anginal Pain",
        "ASY": "Asymptomatic"
    }[x]
)

resting_bp = st.number_input(
    "Resting Blood Pressure",
    1,
    250,
    120
)

cholesterol = st.number_input(
    "Cholesterol",
    1,
    700,
    200
)

fasting_bs = st.selectbox(
    "Fasting Blood Sugar Above 120 mg/dL",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

resting_ecg = st.selectbox(
    "Resting ECG",
    ["Normal", "ST", "LVH"]
)

max_hr = st.number_input(
    "Maximum Heart Rate",
    30,
    250,
    150
)

exercise_angina = st.selectbox(
    "Exercise-Induced Angina",
    ["N", "Y"],
    format_func=lambda x: "Yes" if x == "Y" else "No"
)

oldpeak = st.number_input(
    "Oldpeak",
    min_value=-5.0,
    max_value=10.0,
    value=0.0,
    step=0.1
)

st_slope = st.selectbox(
    "ST Slope",
    ["Up", "Flat", "Down"]
)


patient = pd.DataFrame([{
    "Age": age,
    "Sex": sex,
    "ChestPainType": chest_pain,
    "RestingBP": resting_bp,
    "Cholesterol": cholesterol,
    "FastingBS": fasting_bs,
    "RestingECG": resting_ecg,
    "MaxHR": max_hr,
    "ExerciseAngina": exercise_angina,
    "Oldpeak": oldpeak,
    "ST_Slope": st_slope
}])


patient = pd.get_dummies(patient, dtype=int)

patient = patient.reindex(
    columns=model_columns,
    fill_value=0
)


if st.button("Predict"):
    scaled_patient = scaler.transform(patient)
    prediction = model.predict(scaled_patient)[0]

    if prediction == 1:
        st.error("The model predicts a possibility of heart disease.")
    else:
        st.success("The model predicts no indication of heart disease.")


st.caption(
    "For educational purposes only. This result is not a medical diagnosis."
)