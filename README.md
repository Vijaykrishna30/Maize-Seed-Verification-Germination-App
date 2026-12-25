# 🌽 AgriVision AI

### Multi-Agent Deep Learning Framework for Maize Seed Quality Assessment & Germination Prediction

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.9%2B-blue.svg](https://img.shields.io/badge/Python-3.9%2B-blue.svg)" alt="Python"/>   \<img src="[https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)" alt="PyTorch"/>   \<img src="[https://img.shields.io/badge/TensorFlow-Keras-ff6f00.svg](https://img.shields.io/badge/TensorFlow-Keras-ff6f00.svg)" alt="TensorFlow"/>   \<img src="[https://img.shields.io/badge/Streamlit-Application-FF4B4B.svg](https://img.shields.io/badge/Streamlit-Application-FF4B4B.svg)" alt="Streamlit"/>   \<img src="[https://img.shields.io/badge/Accuracy-85.90%25-brightgreen.svg](https://img.shields.io/badge/Accuracy-85.90%25-brightgreen.svg)" alt="Reported Accuracy"/>   \<img src="[https://img.shields.io/badge/License-MIT-green.svg](https://img.shields.io/badge/License-MIT-green.svg)" alt="MIT License"/> \</p>

**AgriVision AI** is a research-oriented computer vision and deep learning framework designed to support maize seed verification, seed quality classification, and germination-related decision-making.

The project combines **PyTorch, TensorFlow/Keras, and Streamlit** in a multi-stage processing architecture. It integrates image-based seed analysis with environmental parameters to provide seed quality assessments and germination-related estimates.

The framework explores the application of deep learning in agricultural quality assessment and aims to make computer vision-based seed inspection more accessible through an interactive application.

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Research Motivation](#-research-motivation)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Processing Workflow](#-processing-workflow)
- [Technology Stack](#-technology-stack)
- [Model Performance](#-model-performance--evaluation)
- [Repository Structure](#-repository-structure)
- [Installation](#-installation--setup)
- [Running the Application](#-running-the-application)
- [Configuration](#-configuration)
- [Evaluation and Reproducibility](#-evaluation-and-reproducibility)
- [Research and Patent Publication](#-research-and-patent-publication)
- [Current Limitations](#-current-limitations)
- [Development Roadmap](#-development-roadmap)
- [Contributing](#-contributing)
- [Maintainer](#-maintainer)
- [License](#-license)

---

## 🔍 Project Overview

Traditional seed quality assessment can involve manual inspection and laboratory-based evaluation. AgriVision AI explores how computer vision and deep learning can assist this process.

The framework organizes the assessment pipeline into three specialized stages:

| Stage   | Component                    | Responsibility                                       |
| ------- | ---------------------------- | ---------------------------------------------------- |
| Agent 1 | Species Verification         | Image reconstruction and anomaly assessment          |
| Agent 2 | Seed Quality Classification  | Good Quality / Bad Quality classification            |
| Agent 3 | Germination Decision Support | Environmental parameter-based estimates and guidance |

The application combines these stages through an interactive Streamlit interface.

### Project Objectives

- Develop an image-based maize seed verification pipeline.
- Explore deep convolutional autoencoders for image anomaly detection.
- Apply CNN-based classification for seed quality assessment.
- Integrate image classification outputs with environmental parameters.
- Provide an accessible interface for seed analysis and decision support.
- Document model evaluation and support further research and development.

---

## ✨ Key Features

### 1. Automated Species Verification

**Framework:** TensorFlow / Keras

The first processing stage uses a Deep Convolutional Autoencoder to evaluate uploaded seed images.

Key operations:

- Image reconstruction using a trained autoencoder.
- Reconstruction error calculation using Mean Squared Error (MSE).
- Threshold-based verification.
- Identification of images that differ from the learned maize seed patterns.

The verification threshold can be adjusted to control the sensitivity of the image assessment.

### 2. Deep Learning-Based Seed Quality Classification

**Framework:** PyTorch

The second stage uses a three-stage Convolutional Neural Network.

Key operations:

- Convolution-based image feature extraction.
- Max-pooling operations.
- Dropout-based regularization.
- Binary seed quality classification.

Classification categories:

- Good Quality
- Bad Quality

The model provides a classification result and associated probability score.

### 3. Germination and Agronomic Decision Support

The third stage combines seed classification results with environmental parameters.

Inputs include:

- Seed quality classification.
- Temperature (°C).
- Relative humidity (RH %).

Expected outputs include:

- Germination-related estimates.
- Expected germination window.
- Environmental condition assessment.
- Agronomic guidance.

**Important:** This component provides experimental decision support. Its predictions should not be interpreted as scientifically validated guarantees of field germination.

### 4. Interactive Streamlit Dashboard

The application provides:

- Seed image upload.
- Integrated model-processing workflow.
- Adjustable verification sensitivity.
- Classification result visualization.
- Environmental parameter inputs.
- Germination-related assessment.

---

## 🏗️ System Architecture

AgriVision AI follows a three-stage processing architecture using TensorFlow/Keras and PyTorch.

```text
                    ┌──────────────────────────┐
                    │    Uploaded Seed Image   │
                    └────────────┬─────────────┘
                                 │
                                 ▼
┌──────────────────────────────────────────────────────┐
│ AGENT 1: SPECIES VERIFICATION                        │
│                                                      │
│ Framework: TensorFlow / Keras                        │
│ Model: Deep Convolutional Autoencoder                │
│ Operation: Image Reconstruction + MSE Calculation   │
│ Output: Verification Result                          │
└────────────────────────┬─────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────┐
│ AGENT 2: SEED QUALITY CLASSIFICATION                 │
│                                                      │
│ Framework: PyTorch                                   │
│ Model: Three-Stage CNN                               │
│ Operation: Image Feature Extraction + Classification│
│ Output: Good Quality / Bad Quality                   │
└────────────────────────┬─────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────┐
│ AGENT 3: GERMINATION DECISION SUPPORT                │
│                                                      │
│ Inputs: Quality Result + Temperature + Humidity      │
│ Operation: Environmental Parameter Assessment       │
│ Output: Germination Estimates + Guidance             │
└────────────────────────┬─────────────────────────────┘
                         │
                         ▼
                  ┌────────────────────┐
                  │ Streamlit Dashboard│
                  │ Results & Guidance │
                  └────────────────────┘
```

### Processing Pipeline

1. The user uploads a seed image through the application.
2. The first stage evaluates the image using the trained autoencoder.
3. The verification result determines whether the image proceeds through the intended classification workflow.
4. The second stage performs seed quality classification using the PyTorch CNN.
5. The third stage combines the quality result with environmental parameters.
6. The dashboard displays the assessment and corresponding guidance.

---

## 🧰 Technology Stack

| Category                 | Technologies                                    |
| ------------------------ | ----------------------------------------------- |
| Programming Language     | Python                                          |
| Deep Learning Frameworks | PyTorch, TensorFlow, Keras                      |
| Computer Vision          | Convolutional Neural Networks, Autoencoders     |
| Model Processing         | Image Reconstruction, MSE, Image Classification |
| Application Framework    | Streamlit                                       |
| Model Formats            | `.pth`, `.keras`                                |
| Evaluation               | Accuracy, Precision, Recall, ROC-AUC            |
| Version Control          | Git, GitHub                                     |

---

## 📊 Model Performance & Evaluation

The seed quality classification model has a reported evaluation accuracy of **85.90%**.

The documented evaluation set contains 5,000 samples:

- 2,000 Bad Quality samples.
- 3,000 Good Quality samples.

### Reported Evaluation Metrics

| Metric                          | Reported Score |
| ------------------------------- | -------------: |
| Overall Classification Accuracy |     **85.90%** |
| Good Seeds - Precision          |         86.58% |
| Good Seeds - Recall             |         90.53% |
| Bad Seeds - Precision           |         84.76% |
| Bad Seeds - Recall              |         78.95% |
| ROC-AUC                         |         0.5549 |

### Evaluation Reports

Detailed evaluation artifacts are available in the [`Test_results/`](Test_results/) directory.

| File                        | Description                      |
| --------------------------- | -------------------------------- |
| `classification_report.csv` | Per-class classification metrics |
| `confusion_matrix.png`      | Classification confusion matrix  |
| `evaluation_metrics.txt`    | Evaluation output                |
| `model_performance.json`    | Structured evaluation metrics    |
| `roc_curve.png`             | ROC curve visualization          |
| `README.md`                 | Evaluation report documentation  |

### Performance Interpretation

The reported accuracy of 85.90% indicates the proportion of correctly classified samples at the evaluated classification threshold.

However, the reported ROC-AUC of 0.5549 indicates weak discrimination across classification thresholds.

This is an important limitation that requires further investigation, including:

- Prediction probability validation.
- Class-label verification.
- Evaluation methodology review.
- Independent test-set validation.
- Model calibration and performance improvement.

The reported accuracy should not be interpreted independently of the other evaluation metrics.

---

## 📁 Repository Structure

```text
Maize-Seed-Verification-Germination-App/
│
├── app.py
│   └── Main Streamlit application and processing workflow
│
├── agent1_best_maize_autoencoder.keras
│   └── Trained TensorFlow/Keras autoencoder
│
├── best_seed_model.pth
│   └── Trained PyTorch CNN classifier
│
├── requirements.txt
│   └── Python project dependencies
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

## 🚀 Installation & Setup

### Prerequisites

- Python 3.9 or later.
- Git.
- Git LFS, if required for downloading model files tracked through Git LFS.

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

If the model files are managed using Git LFS:

```bash
git lfs install

git lfs pull
```

### 4. Launch the Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

---

## ⚙️ Configuration

### Species Verification Sensitivity

The application includes an adjustable reconstruction-error threshold.

| Parameter         |  Value |
| ----------------- | -----: |
| Minimum Threshold | 0.0010 |
| Maximum Threshold | 0.1000 |
| Default Threshold | 0.0300 |

The threshold controls the sensitivity of the autoencoder-based verification stage.

### Environmental Parameters

The project documents the following reference values:

| Parameter                   | Reference Value |
| --------------------------- | --------------- |
| Temperature                 | 25°C–30°C       |
| Relative Humidity           | 60%–70%         |
| Expected Germination Window | 5–7 days        |

These values are project reference parameters, not universal agricultural recommendations or experimentally guaranteed outcomes.

---

## 🧪 Evaluation and Reproducibility

Reproducible evaluation is important for assessing the reliability of machine learning systems.

The repository includes evaluation artifacts to make the reported classification performance inspectable.

Future evaluation improvements include:

- Documenting the original dataset source.
- Recording dataset licensing and attribution.
- Publishing the training, validation, and test split methodology.
- Recording model training configurations.
- Documenting preprocessing and image normalization.
- Validating model predictions against independent samples.
- Tracking changes in evaluation metrics across model versions.

The reported 5,000-sample evaluation should be interpreted according to the actual dataset split and methodology used.

---

## 📜 Research and Patent Publication

AgriVision AI is associated with a research contribution published in the Indian Patent Office Journal.

### Published Patent Application

**Invention Title:**

*A Framework using Deep Learning for Predicting Germination and Evaluating the Quality of Maize Seeds*

| Patent Information | Details                                          |
| ------------------ | ------------------------------------------------ |
| Application Number | 202641029275 A                                   |
| Filing Date        | 11 March 2026                                    |
| Publication Date   | 20 March 2026                                    |
| Publication        | Indian Patent Office Journal, Issue 12/2026      |
| Applicant          | NRI Institute of Technology                      |
| Inventor           | T. Vijaya Krishna (as listed in the publication) |

**Patent Publication Document:**

[View Published Patent Application (PDF)](https://drive.google.com/file/d/1fNsjpYsVwctJVkmnxY4CpESy8n_A86eW/view?usp=sharing)

**Publication Status:** Published patent application. This reference does not represent a granted patent.

The patent application is associated with the research contribution concerning deep learning-based maize seed quality evaluation and germination prediction.

---

## ⚠️ Current Limitations

AgriVision AI is an evolving research and development project.

Current limitations include:

- The reported ROC-AUC score requires further investigation.
- Classification performance requires additional independent validation.
- Autoencoder-based verification depends on learned image patterns and threshold configuration.
- Germination estimates require validation against actual experimental observations.
- Environmental sensor integration is not included in the documented current implementation.
- Edge deployment and multi-crop support remain future development goals.

The framework is intended for experimental research and decision support, not as a replacement for certified seed testing or laboratory assessment.

---

## 🗺️ Development Roadmap

The following improvements are planned.

### Model Development

- [ ] Investigate and improve ROC-AUC performance.
- [ ] Evaluate model calibration and classification reliability.
- [ ] Validate performance on independent datasets.
- [ ] Improve robustness to different image-capture conditions.

### System Development

- [ ] Add automated testing for image processing and model inference.
- [ ] Improve error handling and application reliability.
- [ ] Improve documentation and reproducibility.
- [ ] Introduce versioned model evaluation reports.

### Future Extensions

- [ ] Explore ONNX and TensorFlow Lite deployment.
- [ ] Integrate IoT environmental sensors through MQTT or REST interfaces.
- [ ] Explore support for soybean, wheat, and rice seed varieties.
- [ ] Investigate offline deployment on agricultural devices.

---

## 🤝 Contributing

Contributions, suggestions, bug reports, and technical discussions are welcome.

AgriVision AI aims to provide a documented and extensible foundation for further research and development in agricultural computer vision.

### How to Contribute

1. Fork the repository.
2. Create a separate feature branch.
3. Implement your changes.
4. Test your changes.
5. Commit your work with a meaningful commit message.
6. Open a Pull Request describing the changes.

### Contribution Guidelines

- Keep contributions focused and well documented.
- Follow consistent Python coding practices.
- Include relevant tests when introducing new functionality.
- Document modifications to model architecture and evaluation.
- Do not commit private datasets, credentials, or sensitive information.
- Provide reproducible details when reporting bugs.

For questions, bug reports, and feature requests, use:

[GitHub Issues](https://github.com/Vijaykrishna30/Maize-Seed-Verification-Germination-App/issues)

---

## 👨‍💻 Maintainer

**Vijaykrishna Tadiboyina**
**Project Creator & Primary Maintainer**

AgriVision AI was developed as a research-oriented deep learning framework for maize seed quality assessment and germination decision support.

Project responsibilities include:

- System architecture and processing pipeline development.
- Computer vision and deep learning model integration.
- TensorFlow/Keras and PyTorch implementation.
- Streamlit application development.
- Model evaluation and performance documentation.
- Codebase improvements and project documentation.
- Planning and implementing future enhancements.

For technical discussions, bug reports, and contributions, please use the repository's GitHub Issues section.

**GitHub Profile:**
[https://github.com/Vijaykrishna30](https://github.com/Vijaykrishna30)

**Project Repository:**
[https://github.com/Vijaykrishna30/Maize-Seed-Verification-Germination-App](https://github.com/Vijaykrishna30/Maize-Seed-Verification-Germination-App)

---

## 📄 License

This project is distributed under the **MIT License**.

See the [`LICENSE`](LICENSE) file for the complete licence terms.

---

## 🙏 Acknowledgments

AgriVision AI explores the intersection of deep learning, computer vision, and agricultural decision support.

The project uses open-source technologies including:

- PyTorch
- TensorFlow
- Keras
- Streamlit

We welcome researchers, developers, and contributors interested in agricultural AI and computer vision to explore the project and contribute to its future development.

---

\<p align="center">
&#x20; \<b>AgriVision AI\</b>\<br/>
&#x20; Applying Deep Learning and Computer Vision to Agricultural Seed Assessment.
\</p>
