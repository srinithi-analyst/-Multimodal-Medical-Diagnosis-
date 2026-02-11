import os
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import cv2

# Define Paths
BASE_DIR = r"Simplified_Multimodal_Medical_Diagnosis"
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
IMAGE_DIR = os.path.join(DATA_DIR, "images", "chest_xray")
TEXT_FILE = os.path.join(DATA_DIR, "text", "symptoms.csv")
NUMERIC_FILE = os.path.join(DATA_DIR, "numeric", "patient_data.csv")

os.makedirs(MODELS_DIR, exist_ok=True)

print("Starting Model Training (Lightweight Version)...")

# ==========================================
# 1. Image Model (MLP instead of CNN)
# ==========================================
print("\n--- Training Image Model (MLP) ---")
# Reason: TensorFlow is too large for this environment. Using MLP (Neural Network) from Scikit-Learn.

IMG_SIZE = (64, 64) # Smaller size for MLP

def load_images_and_labels(directory):
    images = []
    labels = []
    # 0 = Normal, 1 = Pneumonia
    for label_name, label_val in [('NORMAL', 0), ('PNEUMONIA', 1)]:
        path = os.path.join(directory, label_name)
        if not os.path.exists(path):
            continue
        for filename in os.listdir(path):
            img_path = os.path.join(path, filename)
            try:
                img = cv2.imread(img_path)
                if img is None: continue
                img = cv2.resize(img, IMG_SIZE)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Ensure RGB
                images.append(img.flatten()) # Flatten for MLP
                labels.append(label_val)
            except Exception as e:
                pass
    return np.array(images), np.array(labels)

# Load data
print("Loading images...")
X_train_img, y_train_img = load_images_and_labels(os.path.join(IMAGE_DIR, 'train'))
X_val_img, y_val_img = load_images_and_labels(os.path.join(IMAGE_DIR, 'val'))

# Normalize
X_train_img = X_train_img / 255.0
X_val_img = X_val_img / 255.0

print(f"Training on {len(X_train_img)} images...")

# Train MLP
mlp_image = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=200, random_state=42)
mlp_image.fit(X_train_img, y_train_img)

# Save
joblib.dump(mlp_image, os.path.join(MODELS_DIR, 'image_model.pkl'))
print("Image model saved as image_model.pkl")


# ==========================================
# 2. Text Model
# ==========================================
print("\n--- Training Text Model ---")
df_text = pd.read_csv(TEXT_FILE)
X_text = df_text['text']
y_text = df_text['label']

tfidf = TfidfVectorizer(max_features=1000)
X_text_tfidf = tfidf.fit_transform(X_text)

clf_text = LogisticRegression()
clf_text.fit(X_text_tfidf, y_text)

joblib.dump(clf_text, os.path.join(MODELS_DIR, 'text_model.pkl'))
joblib.dump(tfidf, os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl'))
print("Text model saved.")

# ==========================================
# 3. Numeric Model
# ==========================================
print("\n--- Training Numeric Model ---")
df_num = pd.read_csv(NUMERIC_FILE)
X_num = df_num[['age', 'oxygen_level', 'temperature']]
y_num = df_num['label']

scaler = StandardScaler()
X_num_scaled = scaler.fit_transform(X_num)

clf_num = RandomForestClassifier(n_estimators=50, random_state=42)
clf_num.fit(X_num_scaled, y_num)

joblib.dump(clf_num, os.path.join(MODELS_DIR, 'numeric_model.pkl'))
joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.pkl'))
print("Numeric model saved.")

# ==========================================
# 4. Multimodal Fusion Model
# ==========================================
print("\n--- Training Fusion Model ---")
# Simulate fusion data 
n_samples = 200
fusion_data = []

print("Generating synthetic fusion data...")
for i in range(n_samples):
    label = np.random.randint(0, 2)
    
    # 1. Image Prob (Simulate model output)
    if label == 1:
        img_prob = np.random.uniform(0.6, 1.0)
        text_prob = np.random.uniform(0.6, 1.0)
        num_prob = np.random.uniform(0.6, 1.0)
    else:
        img_prob = np.random.uniform(0.0, 0.4)
        text_prob = np.random.uniform(0.0, 0.4)
        num_prob = np.random.uniform(0.0, 0.4)
        
    fusion_data.append([img_prob, text_prob, num_prob, label])

fusion_df = pd.DataFrame(fusion_data, columns=['img_prob', 'text_prob', 'num_prob', 'label'])

X_fusion = fusion_df[['img_prob', 'text_prob', 'num_prob']]
y_fusion = fusion_df['label']

meta_model = LogisticRegression()
meta_model.fit(X_fusion, y_fusion)

joblib.dump(meta_model, os.path.join(MODELS_DIR, 'multimodal_model.pkl'))
print("Fusion model saved.")

print("\nAll models trained and saved successfully!")
