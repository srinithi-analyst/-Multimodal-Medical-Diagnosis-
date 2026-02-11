import json
import os

NOTEBOOKS_DIR = "Simplified_Multimodal_Medical_Diagnosis/notebooks"
filename = "text_model.ipynb"

TEXT_MODEL_CODE = r"""
# Text Model: Symptom Analysis
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load Data
df = pd.read_csv('../data/text/symptoms.csv')
print(df.head())

X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

tfidf = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

clf = LogisticRegression()
clf.fit(X_train_tfidf, y_train)

y_pred = clf.predict(X_test_tfidf)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

joblib.dump(clf, '../models/text_model.pkl')
joblib.dump(tfidf, '../models/tfidf_vectorizer.pkl')
print("Model and vectorizer saved.")
"""

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["# Text Model Notebook\n"]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in TEXT_MODEL_CODE.split("\n")]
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
