import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

FEATURES = ["pclass", "sex", "age", "fare"]

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "model.joblib"
    return joblib.load(model_path)


st.title("🚢 Titanic Survival Predictor")

st.write(
    "Explore how passenger details affect the model's "
    "prediction of survival on the Titanic."
)

st.subheader("Enter Passenger Details")

pclass = st.selectbox("Ticket Class", [1, 2, 3])

sex = st.radio(
    "Sex",
    ["Female", "Male"],
    horizontal=True
)

age = st.slider("Passenger Age", 1, 80, 30)

fare = st.slider("Ticket Fare", 0, 500, 30)

if st.button("Predict Survival", type="primary"):

    try:
        model = load_model()

        sex_value = 1 if sex == "Female" else 0

        passenger = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        probability = model.predict_proba(passenger)[0][1]
        prediction = model.predict(passenger)[0]

        st.subheader("Prediction Result")

        st.metric(
            "Estimated Survival Probability",
            f"{probability:.1%}"
        )

        if prediction == 1:
            st.success("The model predicts: Survived")
        else:
            st.error("The model predicts: Not Survived")

    except FileNotFoundError:
        st.error("Model file is missing. Please upload model.joblib.")

    except Exception:
        st.error("Unable to make a prediction. Please check your inputs and model file.")

st.divider()

st.caption(
    "Educational project using a Decision Tree Classifier trained "
    "on the Seaborn Titanic dataset. Predictions are estimates "
    "from historical data, not real-world advice."
)
