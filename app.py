import streamlit as st 
import pickle 
import numpy as np 
st.set_page_config(page_title="Student Marks Predictor", page_icon="📘") 
st.title(" Student Marks Prediction") 
st.write("Predict marks based on study hours using a trained ML model (Linear Regression).") 
# Load the model 
@st.cache_resource 
def load_model():
    with open("student_marks_model.pkl", "rb") as f:
        return pickle.load(f)
    model = load_model() 
# Input 
hours = st.number_input("Enter study hours:", min_value=0.0, max_value=24.0, value=2.0, step=0.5) 
# Predict button 
if st.button("Predict Marks"):
    pred = model.predict(np.array([[hours]]))[0]
    st.success(f"Predicted Marks: {pred:.2f}") 
st.caption("Built with Streamlit • Model: Linear Regression")
