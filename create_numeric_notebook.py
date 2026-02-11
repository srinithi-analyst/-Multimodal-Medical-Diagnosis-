import json
import os

NOTEBOOKS_DIR = "Simplified_Multimodal_Medical_Diagnosis/notebooks"
filename = "numeric_model.ipynb"

# Ensure dirs exist
os.makedirs(NOTEBOOKS_DIR, exist_ok=True)

NUMERIC_MODEL_CODE = r"""
# Numeric Model: Patient Vitals Analysis
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load Data
df = pd.read_csv('../data/numeric/patient_data.csv')
print(df.head())

X = df[['age', 'oxygen_level', 'temperature']]
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train_scaled, y_train)

y_pred = clf.predict(X_test_scaled)
print("Accuracy:", accuracy_score(y_test, y_pred))

joblib.dump(clf, '../models/numeric_model.pkl')
joblib.dump(scaler, '../models/scaler.pkl')
print("Model and scaler saved.")
"""

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["# Numeric Model Notebook\n"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in NUMERIC_MODEL_CODE.split("\n")]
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
