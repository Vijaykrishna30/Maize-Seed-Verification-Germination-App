# 🌽 AgriVision AI: Multi-Agent Deep Learning Framework for Maize Seed Quality & Germination Prediction

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9%2B-ee4c2c.svg)](https://pytorch.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20%2B-ff6f00.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.52%2B-FF4B4B.svg)](https://streamlit.io/)
[![Accuracy](https://img.shields.io/badge/Accuracy-85.90%25-brightgreen.svg)](Test_results/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**AgriVision AI** is a multi-agent deep learning and computer vision framework designed to support maize seed species verification, quality classification, and germination decision-making.

The system combines **PyTorch, TensorFlow/Keras, and Streamlit** to organize seed inspection into three specialized processing stages. It analyzes uploaded seed images, evaluates seed quality, and combines classification results with environmental parameters to provide germination-related estimates and agronomic guidance.

The project explores how computer vision and machine learning can support agricultural seed assessment through an integrated application.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Technology Stack](#-technology-stack)
- [Model Performance](#-model-performance--evaluation)
- [Repository Structure](#-repository-structure)
- [Installation](#-installation--setup)
- [Running the Application](#-running-the-application)
- [Configuration](#-configuration)
- [Limitations](#-current-limitations)
- [Roadmap](#-roadmap)
- [Contributing](#-contributing)
- [Maintainer](#-maintainer)
- [License](#-license)

---

## 🔍 Overview

AgriVision AI follows a three-stage processing architecture:

1. **Species Verification:** Checks whether an uploaded image resembles the expected maize seed input using a convolutional autoencoder and reconstruction error analysis.
2. **Seed Quality Classification:** Uses a convolutional neural network to classify maize seeds into Good Quality and Bad Quality categories.
3. **Germination Decision Support:** Combines the quality classification output with temperature and relative humidity inputs to provide germination-related estimates and recommendations.

The application brings these stages together through an interactive Streamlit dashboard.

## 🚀 Key Features

### 1. Automated Species Verification

- Uses a Deep Convolutional Autoencoder implemented with TensorFlow/Keras.
- Performs image reconstruction and calculates Mean Squared Error (MSE).
- Compares reconstruction error against a configurable threshold.
- Helps identify inputs that differ from the expected maize seed image patterns.

### 2. Seed Quality Classification

- Uses a three-stage Convolutional Neural Network implemented with PyTorch.
- Includes convolution, pooling, and dropout operations.
- Classifies seed images into two categories:
  - Good Quality
  - Bad Quality
- Provides classification results and associated probability scores.

### 3. Germination Decision Support

- Uses the seed quality classification result.
- Accepts environmental parameters such as temperature and relative humidity.
- Provides estimated germination windows and agronomic guidance.
- Supports exploration of environmental conditions relevant to maize germination.

**Note:** Germination estimates are decision-support outputs and should not be treated as experimentally validated guarantees of actual field germination.

### 4. Interactive Streamlit Dashboard

- Provides an interface for uploading seed images.
- Integrates the model-processing stages.
- Includes adjustable verification sensitivity.
- Displays classification results and relevant evaluation information.
- Allows users to explore environmental parameters.

---

## 🏗️ System Architecture

AgriVision AI is organized into three specialized processing agents.

```text
                  ┌──────────────────────────┐
                  │     Uploaded Seed Image  │
                  └────────────┬─────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────┐
│ AGENT 1: SPECIES VERIFICATION & ANOMALY DETECTION       │
│                                                         │
│ Framework: TensorFlow / Keras                           │
│ Model: Deep Convolutional Autoencoder                   │
│                                                         │
│ Operation: Image reconstruction and MSE calculation    │
│ Output: Verification result                             │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│ AGENT 2: SEED QUALITY CLASSIFICATION                    │
│                                                         │
│ Framework: PyTorch                                      │
│ Model: Three-Stage CNN                                  │
│                                                         │
│ Operation: Seed image classification                    │
│ Output: Good Quality / Bad Quality + Score              │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│ AGENT 3: GERMINATION & AGRONOMIC DECISION SUPPORT       │
│                                                         │
│ Inputs: Quality Result + Temperature + Relative Humidity│
│                                                         │
│ Operation: Environmental parameter assessment          │
│ Output: Germination estimates and guidance              │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
                  ┌──────────────────────┐
                  │ Streamlit Dashboard  │
                  │ Results & Guidance   │
                  └──────────────────────┘
```

### Processing Workflow

1. The user uploads a maize seed image through the Streamlit interface.
2. Agent 1 processes the image and evaluates its reconstruction error.
3. Verified inputs are passed to Agent 2 for quality classification.
4. Agent 2 generates a quality category and classification score.
5. Agent 3 uses the quality result and environmental parameters.
6. The application displays the resulting assessment and guidance.

---

## 🧰 Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, TensorFlow, Keras |
| Computer Vision | Convolutional Neural Networks, Autoencoders |
| Image Analysis | OpenCV / image-processing components, where configured |
| Application Interface | Streamlit |
| Model Formats | `.pth`, `.keras` |
| Evaluation | Accuracy, Precision, Recall, ROC-AUC |
| Version Control | Git, GitHub |

---

## 📊 Model Performance & Evaluation

The quality classification model was evaluated using a reported test set of **5,000 samples**, consisting of:

- 2,000 Bad Quality samples
- 3,000 Good Quality samples

### Reported Evaluation Results

| Evaluation Metric | Score |
|---|---:|
| Overall Classification Accuracy | **85.90%** |
| Good Seeds - Precision | 86.58% |
| Good Seeds - Recall | 90.53% |
| Bad Seeds - Precision | 84.76% |
| Bad Seeds - Recall | 78.95% |
| ROC-AUC | 0.5549 |

### Evaluation Artifacts

The repository includes evaluation outputs for further inspection:

- Classification report
- Confusion matrix
- Evaluation metrics
- Model performance data
- ROC curve

See the [`Test_results/`](Test_results/) directory.

**Important evaluation note:** The reported accuracy is 85.90%, but the ROC-AUC score of 0.5549 indicates weak class-discrimination performance under the reported evaluation. Accuracy alone is not sufficient to establish model reliability. Further investigation, validation, and model improvement are required before considering the classifier suitable for real-world seed inspection.

---

## 📁 Repository Structure

```text
Maize-Seed-Verification-Germination-App/
│
├── app.py
│   └── Streamlit application and processing pipeline
│
├── agent1_best_maize_autoencoder.keras
│   └── Trained TensorFlow/Keras autoencoder
│
├── best_seed_model.pth
│   └── Trained PyTorch CNN classifier
│
├── requirements.txt
│   └── Python dependencies
│
├── .gitignore
├── .gitattributes
├── LICENSE
│
└── Test_results/
    ├── README.md
    ├── classification_report.csv
    ├── confusion_matrix.png
    ├── evaluation_metrics.txt
    ├── model_performance.json
    └── roc_curve.png
```

---

## 💻 Installation & Setup

### Prerequisites

Make sure the following are installed:

- Python 3.9 or later
- Git
- Git LFS (recommended if model binaries are tracked using Git LFS)

Check your Python installation:

```bash
python --version
```

### 1. Clone the Repository

```bash
git clone https://github.com/Vijaykrishna30/Maize-Seed-Verification-Germination-App.git

cd Maize-Seed-Verification-Germination-App
```

### 2. Create a Virtual Environment

**Windows:**

```powershell
python -m venv .venv

.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python -m venv .venv

source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

If the repository uses Git LFS for model files, initialize and retrieve them:

```bash
git lfs install

git lfs pull
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application should be accessible at:

```text
http://localhost:8501
```

---

## ⚙️ Configuration

### Species Verification Sensitivity

The application provides an adjustable reconstruction-error threshold.

| Parameter | Value |
|---|---:|
| Minimum MSE Threshold | 0.0010 |
| Maximum MSE Threshold | 0.1000 |
| Default MSE Threshold | 0.0300 |

The threshold controls the sensitivity of the autoencoder-based verification stage.

### Environmental Parameters

The application uses environmental inputs such as:

- Temperature (°C)
- Relative Humidity (RH %)

The documented operating ranges are:

| Parameter | Reference Range |
|---|---:|
| Temperature | 25–30°C |
| Relative Humidity | 60–70% |
| Expected Germination Window | 5–7 days |

These are project configuration/reference values, not universal guarantees. Actual germination depends on seed variety, seed condition, soil moisture, substrate, and other environmental factors.

---

## ⚠️ Current Limitations

AgriVision AI is an evolving research and development project. The following limitations should be considered:

- The reported ROC-AUC score requires further investigation and improvement.
- Classification performance needs additional independent validation.
- Species verification depends on the learned image patterns and selected MSE threshold.
- Germination estimates require experimental validation against real germination observations.
- Direct IoT sensor integration is not yet part of the documented implementation.
- Edge deployment and multi-crop support remain future development goals.

The application is intended as an experimental decision-support framework, not a replacement for certified seed testing or agricultural laboratory evaluation.

---

## 🗺️ Roadmap

The following enhancements are planned for future development.

- [ ] **Model Evaluation Improvements:** Investigate ROC-AUC performance, class imbalance, calibration, and generalization.
- [ ] **Edge Deployment:** Explore ONNX and TensorFlow Lite conversion for offline inference.
- [ ] **IoT Sensor Integration:** Integrate environmental telemetry through MQTT or REST-based sensor interfaces.
- [ ] **Multi-Crop Expansion:** Extend verification and classification to soybean, wheat, and rice.
- [ ] **Automated Testing:** Add reproducible tests for image validation and model inference.
- [ ] **Documentation Improvements:** Expand model documentation, dataset information, and setup instructions.

---

## 🤝 Contributing

Contributions, suggestions, and bug reports are welcome.

If you would like to contribute:

1. Fork this repository.
2. Create a feature branch.
3. Make your changes.
4. Test your changes before submitting.
5. Open a Pull Request describing the changes.

### Contribution Guidelines

- Keep changes focused and well documented.
- Follow consistent Python coding practices.
- Include relevant test cases when introducing new functionality.
- Document changes to model architecture and evaluation.
- Do not commit private datasets, credentials, or sensitive information.
- Provide reproducible details when reporting bugs.

For bugs, suggestions, and feature requests, use [GitHub Issues](https://github.com/Vijaykrishna30/Maize-Seed-Verification-Germination-App/issues).

---

## 👨‍💻 Maintainer

**Vijaykrishna Tadiboyina — Project Creator & Primary Maintainer**

I developed AgriVision AI as a multi-agent deep learning framework for maize seed quality assessment and germination decision support.

My responsibilities in the project include:

- Designing the overall system architecture.
- Developing and integrating the computer vision models.
- Implementing the Streamlit application and processing workflow.
- Evaluating model performance and documenting results.
- Maintaining project code, dependencies, and documentation.
- Identifying improvements and planning future enhancements.

For technical discussions, bug reports, and contributions, please use the repository's [GitHub Issues](https://github.com/Vijaykrishna30/Maize-Seed-Verification-Germination-App/issues).

**GitHub:** [Vijaykrishna30](https://github.com/Vijaykrishna30)

---

## 📄 License

This project is licensed under the **MIT License**.

See the [`LICENSE`](LICENSE) file for details.

---

## 🌱 Acknowledgments

AgriVision AI explores the application of deep learning, computer vision, and environmental data analysis to agricultural seed assessment.

The project uses open-source technologies, including PyTorch, TensorFlow, Keras, and Streamlit.

---

**AgriVision AI — Applying Computer Vision and Deep Learning to Agricultural Seed Assessment.**
