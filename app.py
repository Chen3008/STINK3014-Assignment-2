import streamlit as st
import pandas as pd
import pickle

# Load trained model
with open("model.pkl", "rb") as file:
    scaler, som, cluster_map = pickle.load(file)

# Cluster labels and recommended programmes
recommendations = {
    0: (
        "Active, Low-Diet-Quality Customers",
        "Nutrition and Healthy Eating Programme"
    ),
    1: (
        "Active, High-BMI Customers",
        "Weight Management and Sleep Improvement Programme"
    ),
    2: (
        "Low Physical Activity Customers",
        "Beginner Fitness and Physical Activity Programme"
    ),
    3: (
        "High-Stress, High-Step Customers",
        "Stress Management and Structured Exercise Programme"
    )
}

# GUI
st.title("🏋️ HidupSihat Malaysia")
st.subheader("Lifestyle Recommendation System")

st.write("Enter the customer's lifestyle information.")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, value=50)
    bmi = st.number_input("BMI", min_value=1.0, value=28.0)
    workout = st.number_input("Workout Frequency", min_value=0, value=6)
    steps = st.number_input("Average Daily Steps", min_value=0, value=6638)

with col2:
    spend = st.number_input("Monthly Spending (RM)", min_value=0.0, value=60.0)
    stress = st.slider("Stress Level", 1, 10, 3)
    sleep = st.number_input("Sleep Hours", 0.0, 24.0, 7.9)
    diet = st.slider("Diet Quality", 1, 10, 5)

# Prediction
if st.button("Predict Customer Group"):

    new_customer = pd.DataFrame(
        [[age, bmi, workout, steps, spend, stress, sleep, diet]],
        columns=[
            "Age", "BMI", "Workout_Freq", "Avg_Steps",
            "Monthly_Spend", "Stress_Level", "Sleep_Hours",
            "Diet_Quality"
        ]
    )

    scaled_customer = scaler.transform(new_customer)
    bmu = som.winner(scaled_customer[0])
    cluster = cluster_map[bmu]

    label, programme = recommendations[cluster]

    st.success(f"Predicted Cluster: {cluster}")
    st.subheader(label)
    st.info(f"Recommended Programme: {programme}")