import streamlit as st
import requests

st.set_page_config(page_title="Income AI", page_icon="💰")
st.title("💰 Adult Income Prediction")

st.sidebar.header("Input Features")

# Collect 8 Features (Matches API Schema)
age = st.sidebar.number_input("Age", 18, 90, 30)
edu = st.sidebar.number_input("Education (Encoded)", 0, 15, 9)
edu_num = st.sidebar.number_input("Educational Num", 1, 16, 10)
marital = st.sidebar.number_input("Marital Status (Encoded)", 0, 6, 2)
gender = st.sidebar.selectbox("Gender", [0, 1], help="0: Female, 1: Male")
workclass = st.sidebar.number_input("Workclass (Encoded)", 0, 8, 4)
occ = st.sidebar.number_input("Occupation (Encoded)", 0, 14, 1)
hours = st.sidebar.slider("Hours per Week", 1, 100, 40)

if st.button("Predict Income Class"):
    # 1. Prepare payload with ALL 8 features
    payload = {
        "age": age,
        "education": edu,
        "educational_num": edu_num,
        "marital_status": marital,
        "gender": gender,
        "workclass": workclass,
        "occupation": occ,
        "hours_per_week": hours
    }
    
    # 2. Define Docker URL (Requirement #6)
    URL = "http://localhost:8000/predict"
    
    try:
        with st.spinner('Calculating...'):
            response = requests.post(URL, json=payload, timeout=5)
            
        if response.status_code == 200:
            result = response.json()
            st.success(f"### Result: {result['prediction']}")
            st.metric("Confidence", f"{result['confidence']*100:.2f}%")
        else:
            st.error(f"API Error: {response.text}")
            
    except Exception as e:
        st.error(f"Connection failed. Is Docker running? Error: {e}")