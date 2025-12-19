import os
import streamlit as st
import requests

API_URL = os.getenv("API_URL", "http://api:8000")

st.set_page_config(page_title="Income Classifier")
st.title("Adult Income Prediction")

# Create Input Fields
age = st.number_input("Age", 18, 90, 30)
workclass = st.selectbox("Workclass", ["Private", "Self-emp-not-inc", "Local-gov", "State-gov", "Federal-gov"])
education = st.selectbox("Education", ["HS-grad", "Some-college", "Bachelors", "Masters", "Doctorate", "11th"])
educational_num = st.slider("Years of Education", 1, 16, 10)
marital_status = st.selectbox("Marital Status", ["Never-married", "Married-civ-spouse", "Divorced", "Widowed"])
occupation = st.selectbox("Occupation", ["Prof-specialty", "Craft-repair", "Exec-managerial", "Adm-clerical", "Sales"])
gender = st.radio("Gender", ["Male", "Female"])
hours_per_week = st.number_input("Hours per Week", 1, 100, 40)

# Prediction Button
if st.button("Predict"):
    # FastAPI expects {"instances": [ ... ]} per schema
    payload = {
        "instances": [
            {
                "age": age,
                "education": education,
                "educational_num": educational_num,
                "marital_status": marital_status,
                "gender": gender,
                "workclass": workclass,
                "occupation": occupation,
                "hours_per_week": hours_per_week,
            }
        ]
    }

    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        if response.status_code == 200:
            res_json = response.json()
            label = res_json.get("labels", ["?"])[0]
            st.success(f"Prediction: {label}")
        else:
            st.error(f"API error {response.status_code}: {response.text}")
    except Exception as e:
        st.error(f"Connection error: {e}")
