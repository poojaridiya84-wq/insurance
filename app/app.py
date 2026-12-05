import streamlit as st
import pandas as pd
import joblib
import re

st.set_page_config(page_title="Insurance value")
st.title("Insurance Value")
st.write("Fill the details to estimate the medical insurance charges.")

@st.cache_resource
def load_files():
    model=joblib.load("insurance_model.pkl")
    columns=joblib.load("model_columns.pkl")
    return model,columns
model,columns=load_files()
col1,col2=st.columns(2)
col1, col2 = st.columns(2)

with col1: #numericals
    age = st.slider("Age", 18, 64, 35) #a slider from 18 to 64,
    bmi = st.number_input("BMI", 15.0, 55.0, 27.5) #a number box
    children = st.number_input("Children", 0, 5, 1) #a number box

with col2: #characters
    sex = st.radio("Sex", ["female", "male"]) #two round buttons sex = "female" "male"
    smoker = st.radio("Smoker?", ["no", "yes"]) #two round buttons sex = "no" "yes"
    region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"]) #a dropdown

# 4. Predict when the button is clicked
if st.button("Predict cost"):
    person = pd.DataFrame([{"age": age, "sex": sex, "bmi": bmi, "children": children,
                            "smoker": smoker, "region": region}])
    row = pd.get_dummies(person, dtype=int).reindex(columns=columns, fill_value=0)
    cost = model.predict(row)[0]
    st.success(f"Estimated yearly charges: ${cost:,.0f}") #output
    if smoker=="yes":
        st.info("Smoking is the biggest reason for high charges in this data.")
