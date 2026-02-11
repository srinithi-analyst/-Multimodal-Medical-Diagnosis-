import streamlit as st
import pandas as pd
import numpy as np
import joblib
import cv2
from PIL import Image
import os

# --- Page Configuration ---
st.set_page_config(
    page_title="Multimodal Medical Diagnosis System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Aesthetics ---
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        background-color: #007bff;
        color: white;
        border-radius: 8px;
        height: 3em;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #0056b3;
    }
    .metric-card {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
        text-align: center;
    }
    h1 {
        color: #2c3e50;
        font-family: 'Helvetica Neue', sans-serif;
    }
    h2, h3 {
        color: #34495e;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Title and Sidebar ---
st.title("🩺 Simplified Multimodal Medical Diagnosis")
st.markdown("### AI-Powered Pneumonia Detection System")
st.markdown("---")

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3063/3063176.png", width=100)
    st.header("About System")
    st.info(
        """
        This system combines data from three sources to improve diagnostic accuracy:
        1. **Chest X-Ray** (Image Analysis)
        2. **Clinical Notes** (Symptom Analysis)
        3. **Patient Vitals** (Numeric Analysis)
        """
    )
    st.markdown("---")
    st.caption("v1.0.0 | Academic Project")

# --- Load Models ---
@st.cache_resource
def load_artifacts():
    try:
        # Get the absolute path to the directory where app.py is located
        current_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(current_dir, 'models')
        
        # Load classifiers
        image_model = joblib.load(os.path.join(models_dir, 'image_model.pkl'))
        text_model = joblib.load(os.path.join(models_dir, 'text_model.pkl'))
        numeric_model = joblib.load(os.path.join(models_dir, 'numeric_model.pkl'))
        fusion_model = joblib.load(os.path.join(models_dir, 'multimodal_model.pkl'))
        
        # Load transformers
        tfidf = joblib.load(os.path.join(models_dir, 'tfidf_vectorizer.pkl'))
        scaler = joblib.load(os.path.join(models_dir, 'scaler.pkl'))
        
        return image_model, text_model, numeric_model, fusion_model, tfidf, scaler
    except FileNotFoundError:
        st.error("⚠️ Model files not found! Please run `train_models.py` first.")
        st.stop()
    except Exception as e:
        st.error(f"⚠️ Error loading models: {e}")
        st.stop()

image_model, text_model, numeric_model, fusion_model, tfidf_vectorizer, scaler = load_artifacts()

# --- Main Input Interface ---
col1, col2, col3 = st.columns([1, 1, 1], gap="medium")

# 1. Numeric Input (Patient Vitals)
with col1:
    st.subheader("1️⃣ Patient Vitals")
    with st.container(border=True):
        age = st.number_input("Age", min_value=0, max_value=120, value=65, step=1)
        temperature = st.number_input("Body Temperature (°C)", min_value=35.0, max_value=42.0, value=38.5, step=0.1)
        oxygen_level = st.slider("Oxygen Level (SpO2 %)", min_value=70, max_value=100, value=92)
        
        # Immediate Numeric Feedback
        if oxygen_level < 95:
            st.warning("⚠️ Low Oxygen detected")
        if temperature > 37.5:
            st.warning("⚠️ High Fever detected")

# 2. Text Input (Symptoms)
with col2:
    st.subheader("2️⃣ Clinical Symptoms")
    with st.container(border=True):
        symptom_text = st.text_area(
            "Doctor's Notes / Symptoms", 
            height=150,
            placeholder="e.g., Patient complains of chest pain, high fever, and productive cough...",
            value="Patient has a fever and difficulty breathing with a cough."
        )
        st.caption("Describe the patient's condition in natural language.")

# 3. Image Input (X-Ray)
with col3:
    st.subheader("3️⃣ Chest X-Ray")
    with st.container(border=True):
        uploaded_file = st.file_uploader("Upload X-Ray Image", type=["jpg", "jpeg", "png"])
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Scan", use_column_width=True)
        else:
            st.info("Please upload a Chest X-Ray image (JPG/PNG).")

# --- Prediction Logic ---
st.markdown("---")
analyze_btn = st.button("🔍 Analyze Patient Data (Multimodal Fusion)", type="primary")

if analyze_btn:
    with st.spinner("Processing data across all modalities..."):
        try:
            # --- 1. Processing Numeric Data ---
            # Model expects: ['age', 'oxygen_level', 'temperature']
            # Important: Check the order in train_models.py!
            # In train_models.py: X_num = df_num[['age', 'oxygen_level', 'temperature']]
            features = np.array([[age, oxygen_level, temperature]])
            features_scaled = scaler.transform(features)
            num_prob = numeric_model.predict_proba(features_scaled)[0][1] # Prob of class 1 (Pneumonia) of class 1

            # --- 2. Processing Text Data ---
            text_vec = tfidf_vectorizer.transform([symptom_text])
            text_prob = text_model.predict_proba(text_vec)[0][1]

            # --- 3. Processing Image Data ---
            if uploaded_file:
                # Process image
                img = Image.open(uploaded_file).convert('RGB')
                img_array = np.array(img)
                # Training used cv2.imread which loads BGR if not converted, 
                # but in train_models.py I wrote: img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                # So the training data was RGB. PIL loads RGB. We are good.
                
                # Resize to (64, 64) as per training script
                img_resized = cv2.resize(img_array, (64, 64))
                
                # Flatten (64*64*3)
                img_flattened = img_resized.flatten().reshape(1, -1)
                
                # Normalize (0-1)
                img_normalized = img_flattened / 255.0
                
                img_prob = image_model.predict_proba(img_normalized)[0][1]
            else:
                # Handle missing image - Use Neutral 0.5 or handle via UI error
                # For this demo, we can assume typical ambiguity or refuse to predict.
                # Let's use 0.5 (uncertainty) to allow text/numeric to drive decision.
                img_prob = 0.5 
                st.toast("⚠️ No image provided! Using 50% uncertainty for image modality.")

            # --- 4. Fusion ---
            # Model expects: ['img_prob', 'text_prob', 'num_prob']
            fusion_input = np.array([[img_prob, text_prob, num_prob]])
            final_prob = fusion_model.predict_proba(fusion_input)[0][1]
            prediction = "PNEUMONIA" if final_prob > 0.5 else "NORMAL"
            
            # --- Display Results ---
            st.success("Analysis Complete!")
            
            # Layout for results
            res_col1, res_col2 = st.columns([2, 1])

            with res_col1:
                st.subheader("Diagnostic Result")
                if prediction == "PNEUMONIA":
                    st.error(f"🚨 **High Risk of Pneumonia Detected**\n\nConfidence: **{final_prob:.2%}**")
                else:
                    st.success(f"✅ **Patient appears Normal**\n\nConfidence: **{(1-final_prob):.2%}**")
                
                st.progress(float(final_prob))
                st.caption("Probability of Pneumonia (0% - 100%)")

            with res_col2:
                st.write("**Modality Contribution**")
                # Dictionary for display
                metrics = {
                    "Vitals Risk": num_prob,
                    "Symptoms Risk": text_prob,
                    "X-Ray Risk": img_prob
                }
                
                for label, value in metrics.items():
                    st.write(f"{label}")
                    st.progress(float(value))
                    st.caption(f"{value:.1%}")

            # Expandable technical details
            with st.expander("🛠️ View Fusion Details"):
                st.json({
                    "Numeric_Model_Prob": f"{num_prob:.4f}",
                    "Text_Model_Prob": f"{text_prob:.4f}",
                    "Image_Model_Prob": f"{img_prob:.4f}",
                    "Final_Fusion_Prob": f"{final_prob:.4f}"
                })

        except Exception as e:
            st.error(f"An error occurred during analysis: {e}")
            st.code(e)

# --- Footer ---
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #95a5a6;'>
        Simplified Multimodal Learning System for Medical Diagnosis <br> 
        <i>Powered by Scikit-Learn • Streamlit • Python</i>
    </div>
    """, 
    unsafe_allow_html=True
)
