# 🩺 MedFusion — Multimodal Medical Diagnosis System

MedFusion is an **AI-powered multimodal medical diagnosis assistance system** that combines **medical image analysis** and **clinical text processing** to assist in disease prediction.

The system analyzes **chest X-ray images using Convolutional Neural Networks (CNN)** and processes **clinical symptoms/text using Natural Language Processing (NLP) and TF-IDF**. By combining information from both modalities, MedFusion aims to provide a more comprehensive prediction than relying on a single data source.

> ⚠️ **Disclaimer:** This project is intended for educational and research purposes only. It is not a replacement for professional medical diagnosis or clinical decision-making.

---

## 🎯 Problem Statement

Medical diagnosis often involves analyzing multiple sources of information, such as **medical images, patient symptoms, and clinical notes**. Traditional systems may process these sources independently, which can limit the amount of information considered during prediction.

MedFusion addresses this problem by developing a **multimodal AI system** that can process both:

* 🩻 Chest X-ray images
* 📝 Clinical text / symptoms

and use the extracted information to assist in disease prediction.

---

## 💡 Proposed Solution

MedFusion follows a multimodal approach where different AI techniques are used for different types of medical data.

### Image Modality

A **CNN-based deep learning model** is used to analyze chest X-ray images and identify relevant visual patterns associated with diseases.

### Text Modality

Clinical symptoms or medical text are processed using **Natural Language Processing (NLP)**. The text is converted into numerical representations using **TF-IDF (Term Frequency–Inverse Document Frequency)**, which can then be used by a machine learning model for prediction.

### Multimodal Integration

The outputs from the image and text-based models are combined to generate a final prediction, allowing the system to consider information from multiple sources.

---

## ✨ Key Features

* 🩻 **Chest X-ray Classification**

  * Uses CNN-based deep learning for medical image analysis.

* 📝 **Clinical Text Analysis**

  * Processes symptoms and medical descriptions using NLP.

* 🔤 **TF-IDF Feature Extraction**

  * Converts clinical text into numerical feature vectors.

* 🤖 **Multimodal Prediction**

  * Combines image-based and text-based information.

* 🌐 **Interactive Web Application**

  * Provides a user-friendly interface using Streamlit.

* 📊 **Prediction Output**

  * Displays the model's predicted result based on the provided inputs.

---

## 🏗️ System Architecture

```text
                 ┌─────────────────────┐
                 │      User Input     │
                 └──────────┬──────────┘
                            │
                 ┌──────────┴──────────┐
                 │                     │
                 ▼                     ▼
        ┌────────────────┐    ┌─────────────────┐
        │ Chest X-ray    │    │ Clinical Text   │
        │ Image          │    │ / Symptoms      │
        └───────┬────────┘    └────────┬────────┘
                │                      │
                ▼                      ▼
        ┌────────────────┐    ┌─────────────────┐
        │ CNN Model      │    │ NLP Processing  │
        │ Image Features │    │ + TF-IDF        │
        └───────┬────────┘    └────────┬────────┘
                │                      │
                ▼                      ▼
        ┌────────────────┐    ┌─────────────────┐
        │ Image          │    │ Text-based      │
        │ Prediction     │    │ Prediction      │
        └───────┬────────┘    └────────┬────────┘
                │                      │
                └──────────┬───────────┘
                           ▼
                ┌─────────────────────┐
                │ Multimodal Fusion   │
                └──────────┬──────────┘
                           ▼
                ┌─────────────────────┐
                │ Final Prediction    │
                └─────────────────────┘
```

---

## 🔄 Workflow

### 1. Input Collection

The user provides:

* A chest X-ray image
* Clinical symptoms or medical text

### 2. Image Preprocessing

The X-ray image is:

* Loaded into the application
* Resized to the required input dimensions
* Normalized before being passed to the CNN model

### 3. Image Analysis

The preprocessed image is passed through the CNN model.

The CNN learns visual features such as:

* Shapes
* Textures
* Patterns
* Abnormal regions

These features are used to generate an image-based prediction.

### 4. Text Preprocessing

The clinical text is processed using NLP techniques.

Typical preprocessing steps include:

* Text cleaning
* Tokenization
* Normalization
* TF-IDF vectorization

### 5. Text Prediction

The TF-IDF representation is passed to the machine learning model to generate a text-based prediction.

### 6. Multimodal Fusion

The predictions obtained from the image and text modalities are combined to produce a final prediction.

### 7. Result Display

The final result is displayed through the Streamlit interface.

---

## 🧠 Technologies Used

| Technology             | Purpose                            |
| ---------------------- | ---------------------------------- |
| **Python**             | Core programming language          |
| **TensorFlow / Keras** | CNN and deep learning              |
| **Scikit-learn**       | Machine learning and preprocessing |
| **NLP**                | Clinical text processing           |
| **TF-IDF**             | Text feature extraction            |
| **Streamlit**          | Web application                    |
| **NumPy**              | Numerical operations               |
| **Pandas**             | Data processing                    |
| **Matplotlib**         | Visualization                      |

---

## 📁 Project Structure

```text
MedFusion/
│
├── app.py                    # Streamlit application
│
├── models/
│   ├── image_model/
│   └── text_model/
│
├── data/
│   ├── images/
│   └── text/
│
├── notebooks/
│   ├── image_model.ipynb
│   └── text_model.ipynb
│
├── utils/
│   ├── preprocessing.py
│   └── prediction.py
│
├── requirements.txt
│
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone <your-repository-url>
```

### 2. Navigate to the Project

```bash
cd MedFusion
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Application

Start the Streamlit application using:

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 📊 Input and Output

### Input

The application accepts:

```text
1. Chest X-ray Image
2. Clinical Symptoms / Medical Text
```

### Processing

```text
X-ray → Preprocessing → CNN → Image Prediction

Clinical Text → NLP → TF-IDF → Text Prediction

Image Prediction + Text Prediction
                ↓
        Multimodal Fusion
                ↓
        Final Prediction
```

### Output

The system provides:

* Image-based prediction
* Text-based prediction
* Combined multimodal prediction

---

## 🔬 Machine Learning Approach

### CNN for Image Analysis

Convolutional Neural Networks are well suited for image classification because they can automatically learn spatial features from images.

The CNN pipeline consists of:

```text
Input Image
     ↓
Convolution Layers
     ↓
Pooling Layers
     ↓
Feature Extraction
     ↓
Fully Connected Layers
     ↓
Classification
```

### TF-IDF for Clinical Text

TF-IDF represents text numerically based on the importance of words within the dataset.

The general process is:

```text
Clinical Text
     ↓
Text Preprocessing
     ↓
Tokenization
     ↓
TF-IDF Vectorization
     ↓
Machine Learning Model
     ↓
Prediction
```

---

## 🌟 Advantages

* Combines **image and text information**
* Uses deep learning for medical image analysis
* Uses NLP for clinical information
* Provides an interactive interface
* Demonstrates practical application of multimodal AI
* Can be extended with additional medical data modalities

---

## 🔮 Future Enhancements

Future versions of MedFusion can include:

* 🧠 More advanced CNN architectures
* 🔗 Transformer-based clinical text models
* 🩻 Support for additional medical imaging modalities
* 📈 Confidence scores and prediction visualization
* 🧬 Integration of patient metadata
* 🔍 Explainable AI using Grad-CAM
* ☁️ Cloud deployment
* 🔐 Secure patient-data handling
* 📱 Mobile-friendly interface

---

## 📌 Limitations

* Model performance depends on the quality and diversity of the training data.
* Predictions should not be considered medically definitive.
* The system is designed primarily as an academic/research project.
* Real-world clinical deployment would require extensive validation and regulatory approval.

---

## 📚 Learning Outcomes

Through this project, the following concepts were explored:

* Machine Learning
* Deep Learning
* Convolutional Neural Networks
* Natural Language Processing
* TF-IDF
* Multimodal AI
* Model Integration
* Data Preprocessing
* Streamlit Application Development
* AI-based Prediction Systems

---

## 👩‍💻 Author

**Srinithi R**

B.Tech — Artificial Intelligence & Data Science

---

## ⭐ Acknowledgement

This project was developed as an academic project to explore the application of **Artificial Intelligence, Deep Learning, NLP, and Multimodal Machine Learning in healthcare**.
