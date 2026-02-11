import json
import os

NOTEBOOKS_DIR = "Simplified_Multimodal_Medical_Diagnosis/notebooks"
filename = "multimodal_fusion.ipynb"

# Ensure dirs exist
os.makedirs(NOTEBOOKS_DIR, exist_ok=True)

FUSION_MODEL_CODE = r"""
# Multimodal Fusion
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import cv2
import os
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Models
cnn_model = tf.keras.models.load_model('../models/cnn_model.h5')
text_model = joblib.load('../models/text_model.pkl')
tfidf_vectorizer = joblib.load('../models/tfidf_vectorizer.pkl')
numeric_model = joblib.load('../models/numeric_model.pkl')
scaler = joblib.load('../models/scaler.pkl')

print("Models loaded successfully.")

# Simulate Fusion Data
n_samples = 100
fusion_data = []

for i in range(n_samples):
    label = np.random.randint(0, 2)
    
    # 1. Image
    img = np.zeros((150, 150, 3), dtype=np.uint8) 
    if label == 1:
        cv2.rectangle(img, (50, 50), (100, 100), (255, 255, 255), -1)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    
    # 2. Text
    text = "Fever cough" if label == 1 else "Normal breathing"
    text_vectorized = tfidf_vectorizer.transform([text]).toarray()
    
    # 3. Numeric
    numeric = [60, 90, 38.0] if label == 1 else [30, 98, 36.5]
    numeric_scaled = scaler.transform([numeric])
    
    img_pred = cnn_model.predict(img, verbose=0)[0][0]
    text_pred = text_model.predict_proba(text_vectorized)[0][1]
    num_pred = numeric_model.predict_proba(numeric_scaled)[0][1]
    
    fusion_data.append([img_pred, text_pred, num_pred, label])

fusion_df = pd.DataFrame(fusion_data, columns=['img_prob', 'text_prob', 'num_prob', 'label'])
print(fusion_df.head())

X_fusion = fusion_df[['img_prob', 'text_prob', 'num_prob']]
y_fusion = fusion_df['label']

meta_model = LogisticRegression()
meta_model.fit(X_fusion, y_fusion)

print("Fusion Model Coefficients:", meta_model.coef_)

joblib.dump(meta_model, '../models/multimodal_model.pkl')
print("Fusion model saved.")
"""

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["# Multimodal Fusion Notebook\n"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in FUSION_MODEL_CODE.split("\n")]
        }
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"codemirror_mode": {"name": "ipython", "version": 3}, "file_extension": ".py", "mimetype": "text/x-python", "name": "python", "nbconvert_exporter": "python", "pygments_lexer": "ipython3", "version": "3.8.5"}
    },
    "nbformat": 4,
    "nbformat_minor": 4
}
with open(os.path.join(NOTEBOOKS_DIR, filename), "w") as f:
    json.dump(notebook, f, indent=4)
print(f"Created {filename}")
