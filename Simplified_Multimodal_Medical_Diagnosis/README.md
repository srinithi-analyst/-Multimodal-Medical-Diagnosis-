
# 🏥 Simplified Multimodal Medical Diagnosis System

## 1. Project Overview
This project is an end-to-end Machine Learning system designed to predict **Pneumonia** by fusing three distinct data modalities:
1.  **Image**: Chest X-Rays (Processed via MLP/CNN)
2.  **Text**: Clinical symptoms description (Processed via TF-IDF & Logistic Regression)
3.  **Numeric**: Patient vitals like oxygen level, temperature, and age (Processed via Random Forest)

The goal is to demonstrate how **multimodal fusion** (combining features from different sources) can lead to more robust diagnostic systems compared to single-modal approaches.

---

## 2. Dataset Details
This project uses a combination of real and synthetic data for demonstration purposes:
*   **Images**: Derived from the Kaggle Chest X-Ray (Pneumonia) dataset. (Note: The repository includes dummy placeholder images for code execution; replace `data/images` with the real dataset for actual training).
*   **Text (Synthetic)**: Simulated doctor notes describing symptoms (e.g., "Fever, cough, chest pain").
*   **Numeric (Synthetic)**: Simulated patient vitals (Oxygen %, Temperature, Age).

---

## 3. Architecture
The system employs a **Late Fusion** strategy:
1.  **Individual Models**: 
    *   **Image Model**: A Multi-Layer Perceptron (MLP) trained on flattened 64x64 pixel images.
    *   **Text Model**: A Logistic Regression classifier using TF-IDF features (Top 1000 words).
    *   **Numeric Model**: A Random Forest classifier using standardized patient vitals.
2.  **Fusion Layer**:
    *   The probability outputs from the three base models are concatenated into a single feature vector: `[P_image, P_text, P_numeric]`.
    *   A **Meta-Classifier (Logistic Regression)** learns to weigh these probabilities to make a final prediction.

---

## 4. Folder Structure
```
Simplified_Multimodal_Medical_Diagnosis/
│
├── data/
│   ├── images/       # Chest X-Ray images (train/val/test)
│   ├── text/         # symptoms.csv
│   └── numeric/      # patient_data.csv
│
├── notebooks/        # Jupyter Notebooks for analysis
│   ├── image_model.ipynb
│   ├── text_model.ipynb
│   ├── numeric_model.ipynb
│   └── multimodal_fusion.ipynb
│
├── models/           # Trained models (.pkl)
│
├── app.py            # Streamlit Application for Demo
├── requirements.txt  # Python dependencies
└── README.md         # Project documentation
```

---

## 5. How to Run

### Prerequisites
Ensure you have Python 3.8+ installed.

### 1. Installation
Install the required libraries:
```bash
pip install -r requirements.txt
```

### 2. Prepare Data (Optional if already generated)
If starting from scratch, generate the synthetic data:
```bash
# Navigate to parent folder
python generate_data.py
```

### 3. Train Models
Train the Image, Text, Numeric, and Fusion models:
```bash
python train_models.py
```
*This will save all artifacts to the `models/` directory.*

### 4. Run the Application
Launch the interactive web dashboard:
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## 6. Interview-Ready Explanation

**1-Line Summary:**
"I built a multimodal diagnostic system that fuses computer vision, NLP, and structured data analysis to predict pneumonia with higher confidence than single-modality models."

**30-Second Explanation:**
"This project simulates a real-world medical diagnosis pipeline. It processes Chest X-Rays using an MLP, interprets clinical notes using TF-IDF and Logistic Regression, and analyzes patient vitals with Random Forest. The predictions from these three independent models are fed into a meta-classifier (fusion layer) that learns to weigh the evidence from each source to make a final, more accurate diagnosis."

**Multimodal Fusion Explanation:**
"I used a Late Fusion (Decision-Level Fusion) strategy. Instead of merging raw data, which is complex due to different dimensionalities (pixels vs text vs numbers), I trained separate simplified models for each modality. Their output probabilities—representing the model's 'confidence'—were successfully used as features for a final logistic regression model. This allows the system to be robust; for example, if the X-Ray is unclear but symptoms are severe, the system can still flag a high risk."
