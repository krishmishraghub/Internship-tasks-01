import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Configure the page layout
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# App title and educational description
st.title("🚢 Titanic Survival Predictor")
st.caption(
    "This is an educational example. The underlying Decision Tree model was trained on the "
    "classic Seaborn Titanic dataset using Class, Sex, Age, and Fare as features. "
    "It is not intended to represent historical truth or real-life survival advice."
)

# Cache model loading to avoid repeated I/O operations
@st.cache_resource
def load_model():
    model_path = 'model.joblib'
    if not os.path.exists(model_path):
        raise FileNotFoundError("The trained model file ('model.joblib') was not found.")
    return joblib.load(model_path)

# Attempt to load the model with user-friendly error handling
try:
    model = load_model()
    model_loaded = True
except Exception as e:
    st.error(f"⚠️ Error loading the model: {str(e)}")
    st.info("Please ensure 'model.joblib' is uploaded and present in the same directory as this app.")
    model_loaded = False

if model_loaded:
    st.subheader("Configure Passenger Characteristics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        pclass = st.selectbox(
            "Passenger Class (pclass)",
            options=[1, 2, 3],
            index=2,
            help="1st = Upper, 2nd = Middle, 3rd = Lower"
        )
        
        sex_label = st.radio(
            "Sex",
            options=["Female", "Male"],
            index=0
        )
        # Map female to 1, male to 0 matching training dataset configuration
        sex = 1 if sex_label == "Female" else 0
        
    with col2:
        age = st.slider(
            "Age",
            min_value=0.42,
            max_value=80.0,
            value=28.0,
            step=1.0
        )
        
        fare = st.slider(
            "Fare Paid (in £)",
            min_value=0.0,
            max_value=512.3292,
            value=32.2,
            step=0.1
        )

    st.markdown("---")

    # Prediction trigger button
    if st.button("Predict Survival Probability", type="primary"):
        try:
            # Assemble input in the exact feature order expected by the model
            # Feature order: ['pclass', 'sex', 'age', 'fare']
            input_data = pd.DataFrame([{
                'pclass': pclass,
                'sex': sex,
                'age': age,
                'fare': fare
            }])
            
            # Obtain probabilities
            probabilities = model.predict_proba(input_data)[0]
            survival_prob = probabilities[1] * 100
            prediction = model.predict(input_data)[0]
            
            st.subheader("Prediction Results")
            
            if prediction == 1:
                st.success(f"🎉 Prediction: Survived!")
            else:
                st.warning(f"🕯️ Prediction: Did Not Survive")
                
            st.metric(label="Calculated Survival Probability", value=f"{survival_prob:.2f}%")
            
        except Exception as e:
            st.error(f"An error occurred during prediction: {str(e)}")
