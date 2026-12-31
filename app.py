import streamlit as st
import pandas as pd
import joblib

# Load the saved model, scaler and column list
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

st.title("Heart Disease Prediction")
st.write("Logistic Regression model. For learning only, not medical advice.")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", 20, 100, 54)
    sex = st.selectbox("Sex", ["M", "F"])
    chest = st.selectbox("Chest Pain Type", ["ASY", "NAP", "ATA", "TA"])
    resting_bp = st.number_input("Resting BP", 80, 200, 130)
    chol = st.number_input("Cholesterol", 85, 610, 237)
    fasting_bs = st.selectbox("Fasting BS > 120 (1 = Yes, 0 = No)", [0, 1])
with col2:
    ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
    max_hr = st.number_input("Max Heart Rate", 60, 202, 138)
    angina = st.selectbox("Exercise Angina", ["N", "Y"])
    oldpeak = st.number_input("Oldpeak", -3.0, 7.0, 0.6, step=0.1)
    slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

if st.button("Predict"):
    patient = pd.DataFrame([{
        "Age": age, "Sex": sex, "ChestPainType": chest, "RestingBP": resting_bp,
        "Cholesterol": chol, "FastingBS": fasting_bs, "RestingECG": ecg,
        "MaxHR": max_hr, "ExerciseAngina": angina, "Oldpeak": oldpeak, "ST_Slope": slope}])

    # Same dummies as training, then match training columns
    patient = pd.get_dummies(patient, columns=["Sex", "ChestPainType", "RestingECG",
                                               "ExerciseAngina", "ST_Slope"], dtype=int)
    patient = patient.reindex(columns=columns, fill_value=0)

    patient_s = scaler.transform(patient)
    pred = model.predict(patient_s)[0]
    prob = model.predict_proba(patient_s)[0][1]

    if pred == 1:
        st.error(f"High risk of heart disease ({prob:.1%})")
    else:
        st.success(f"Low risk of heart disease ({prob:.1%})")