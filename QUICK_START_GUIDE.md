# Quick Start Guide: Multimodal Medical Diagnosis System

If you are opening this project for the first time or on a new machine, follow these steps to get everything running.

## Option A: One-Click Setup (Windows)

Simply double-click the file named `run_project.bat` in this folder. It will automatically:
1.  Install all required Python libraries.
2.  Generate the necessary synthetic data.
3.  Train all the machine learning models.
4.  Launch the web application in your browser.

---

## Option B: Manual Setup (Command Line)

If you prefer to run commands manually, open your terminal (Command Prompt or PowerShell) in this folder:

### 1. Install Dependencies
```bash
pip install -r Simplified_Multimodal_Medical_Diagnosis/requirements.txt
```

### 2. Generate Data (and Download Images)
Create the synthetic patient data and download the real X-ray dataset from Kaggle:
> **Note:** This step requires a Kaggle account. When you run the script, `opendatasets` will ask for your Kaggle username and API key. You can also place your `kaggle.json` in the project root to skip manual entry.

```bash
python generate_data.py
```

### 3. Train Models
Train the Image, Text, Numeric, and Fusion models:
```bash
python train_models.py
```
*(This will save the trained models into the `models/` folder)*

### 4. Launch the App
Start the Streamlit dashboard:
```bash
streamlit run Simplified_Multimodal_Medical_Diagnosis/app.py
```

The app will open automatically at `http://localhost:8501`.
