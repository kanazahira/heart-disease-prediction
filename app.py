import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("lightgbm_smote.pkl")

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ Heart Disease Prediction")
st.write("Prediction using LightGBM + SMOTE")

col1, col2 = st.columns([2,1])

with col1:

    age = st.number_input("Age", 1, 120, 50)

    sex = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    resting_bp = st.number_input(
        "Resting Blood Pressure",
        50,
        250,
        120
    )

    cholesterol = st.number_input(
        "Cholesterol",
        0,
        700,
        200
    )

    fasting_bs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dL",
        ["No", "Yes"]
    )

    max_hr = st.number_input(
        "Max Heart Rate",
        50,
        250,
        150
    )

    exercise_angina = st.selectbox(
        "Exercise Angina",
        ["No", "Yes"]
    )

    oldpeak = st.number_input(
        "Old Peak",
        0.0,
        10.0,
        1.0
    )

    chest_pain = st.selectbox(
        "Chest Pain Type",
        ["ASY", "ATA", "NAP", "TA"]
    )

    ecg = st.selectbox(
        "Resting ECG",
        ["LVH", "Normal", "ST"]
    )

    st_slope = st.selectbox(
        "ST Slope",
        ["Down", "Flat", "Up"]
    )

    predict = st.button("🔍 Predict")

with col2:

    st.subheader("Prediction Result")

    if predict:

        row = {
            "Age": age,
            "Sex": 1 if sex == "Male" else 0,
            "RestingBP": resting_bp,
            "Cholesterol": cholesterol,
            "FastingBS": 1 if fasting_bs == "Yes" else 0,
            "MaxHR": max_hr,
            "ExerciseAngina": 1 if exercise_angina == "Yes" else 0,
            "Oldpeak": oldpeak,

            "ChestPainType_ASY": 0,
            "ChestPainType_ATA": 0,
            "ChestPainType_NAP": 0,
            "ChestPainType_TA": 0,

            "RestingECG_LVH": 0,
            "RestingECG_Normal": 0,
            "RestingECG_ST": 0,

            "ST_Slope_Down": 0,
            "ST_Slope_Flat": 0,
            "ST_Slope_Up": 0,
        }

        row[f"ChestPainType_{chest_pain}"] = 1
        row[f"RestingECG_{ecg}"] = 1
        row[f"ST_Slope_{st_slope}"] = 1

        df_pred = pd.DataFrame([row])

        prob = model.predict_proba(df_pred)[0]

        healthy = prob[0] * 100
        disease = prob[1] * 100

        st.metric(
            "Not Heart Disease",
            f"{healthy:.2f}%"
        )

        st.metric(
            "Heart Disease",
            f"{disease:.2f}%"
        )

        prediction = model.predict(df_pred)[0]

        if prediction == 1:
            st.error("❤️ Heart Disease Detected")
        else:
            st.success("💚 No Heart Disease Detected")