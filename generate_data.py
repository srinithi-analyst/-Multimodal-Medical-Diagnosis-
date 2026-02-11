import os
import numpy as np
import pandas as pd
import cv2
import random
import shutil
import opendatasets as od

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Define paths
BASE_DIR = "Simplified_Multimodal_Medical_Diagnosis"
DATA_DIR = os.path.join(BASE_DIR, "data")
IMAGE_DIR = os.path.join(DATA_DIR, "images", "chest_xray")
TEXT_DIR = os.path.join(DATA_DIR, "text")
NUMERIC_DIR = os.path.join(DATA_DIR, "numeric")

# Ensure directories exist (redundant if already created, but safe)
for split in ['train', 'test', 'val']:
    for category in ['NORMAL', 'PNEUMONIA']:
        os.makedirs(os.path.join(IMAGE_DIR, split, category), exist_ok=True)
os.makedirs(TEXT_DIR, exist_ok=True)
os.makedirs(NUMERIC_DIR, exist_ok=True)

# --- 1. Generate Numeric Data ---
print("Generating Numeric Data...")
def generate_patient_data(n_samples=1000):
    # Simulate data: Pneumonia patients tend to have lower oxygen, higher temp
    # Label 0: Normal, 1: Pneumonia
    labels = np.random.randint(0, 2, n_samples)
    
    ages = np.random.randint(18, 90, n_samples)
    
    # Normal: Oxygen 95-100, Temp 36.5-37.5
    # Pneumonia: Oxygen 85-95, Temp 37.5-39.5
    oxygen = []
    temps = []
    
    for label in labels:
        if label == 0:
            oxygen.append(np.random.randint(95, 101))
            temps.append(np.random.uniform(36.0, 37.2))
        else:
            oxygen.append(np.random.randint(80, 96))
            temps.append(np.random.uniform(37.5, 40.0))
            
    df = pd.DataFrame({
        'age': ages,
        'oxygen_level': oxygen,
        'temperature': np.round(temps, 1),
        'label': labels
    })
    return df

df_numeric = generate_patient_data(1000)
df_numeric.to_csv(os.path.join(NUMERIC_DIR, "patient_data.csv"), index=False)
print(f"Saved {os.path.join(NUMERIC_DIR, 'patient_data.csv')}")

# --- 2. Generate Text Data ---
print("Generating Text Data...")
symptoms_pneumonia = [
    "Fever cough chest pain difficulty breathing",
    "Shortness of breath high fever productive cough",
    "Severe chest pain coughing up phlegm",
    "Fatigue muscle aches chills fever",
    "Rapid breathing sweating shaking chills"
]

symptoms_normal = [
    "Normal breathing no fever no cough",
    "Feeling healthy no chest pain",
    "No symptoms respiratory system clear",
    "Good appetite no fatigue normal temperature",
    "Energetic no breathing issues"
]

def generate_symptom_text(n_samples=1000):
    texts = []
    labels = []
    
    for _ in range(n_samples):
        label = np.random.randint(0, 2)
        if label == 0:
            text = random.choice(symptoms_normal)
        else:
            text = random.choice(symptoms_pneumonia)
        
        # Add some noise/variation
        words = text.split()
        if random.random() > 0.5:
            random.shuffle(words)
        
        texts.append(" ".join(words))
        labels.append(label)
        
    df = pd.DataFrame({'text': texts, 'label': labels})
    return df

df_text = generate_symptom_text(1000)
df_text.to_csv(os.path.join(TEXT_DIR, "symptoms.csv"), index=False)
print(f"Saved {os.path.join(TEXT_DIR, 'symptoms.csv')}")

# --- 3. Copy Real Image Data from Local Source ---
print("Copying Real Image Data from Local Source...")

# Define source and destination paths
# User provided path: c:\Users\DELL\Downloads\archive (12)\chest_xray
# Note: The source folder 'chest_xray' inside 'archive (12)' contains 'train', 'test', 'val' directly.

local_source_path = r"c:/Users/DELL/Downloads/archive (12)/chest_xray" 
target_chest_xray = os.path.join(DATA_DIR, "images", "chest_xray")

# Verify local source exists
if os.path.exists(local_source_path):
    print(f"Found local dataset at: {local_source_path}")
    
    # Remove existing dummy structure if it exists
    if os.path.exists(target_chest_xray):
        print(f"Removing existing directory: {target_chest_xray}")
        shutil.rmtree(target_chest_xray)
    
    # Create the parent directory (images) if it doesn't exist
    os.makedirs(os.path.dirname(target_chest_xray), exist_ok=True)
    
    # Copy the folder
    # We want to copy the contents of local_source_path to target_chest_xray
    # shutil.copytree requires destination to NOT exist (prior to Python 3.8). 
    # But strictly speaking, we want 'chest_xray' folder from source to be the 'chest_xray' folder in target.
    
    print("Copying files... This may take a moment.")
    try:
        shutil.copytree(local_source_path, target_chest_xray)
        print("Real images copied successfully to:", target_chest_xray)
    except Exception as e:
        print(f"Error copying files: {e}")
        # If specific error like 'destination exists', we might need to handle it, but we removed it above.

    
    # Verify structure
    for split in ['train', 'test', 'val']:
        for cat in ['NORMAL', 'PNEUMONIA']:
            path = os.path.join(target_chest_xray, split, cat)
            if os.path.exists(path):
                # Count files
                files = os.listdir(path)
                print(f"Verified {split}/{cat}: {len(files)} images")
            else:
                 # Check for nested structure which sometimes happens with unzip (chest_xray/chest_xray)
                 nested_path = os.path.join(target_chest_xray, "chest_xray", split, cat)
                 if os.path.exists(nested_path):
                     print(f"Verified (nested) {split}/{cat}: {len(os.listdir(nested_path))} images")
                 else:
                    print(f"Warning: directory {path} not found")

else:
    print(f"Local source path not found at {local_source_path}. Please check the path.")


