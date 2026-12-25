# 🌽 AgriVision AI: Multi-Agent Deep Learning Framework for Maize Seed Quality & Germination Prediction

[![Python Version](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/PyTorch-2.9%2B-ee4c2c.svg)](https://pytorch.org/)
[![Framework](https://img.shields.io/badge/TensorFlow-2.20%2B-ff6f00.svg)](https://www.tensorflow.org/)
[![UI](https://img.shields.io/badge/Streamlit-1.52%2B-FF4B4B.svg)](https://streamlit.io/)
[![Model Accuracy](https://img.shields.io/badge/Accuracy-85.90%25-brightgreen.svg)]()
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**AgriVision AI** is an enterprise-grade, multi-agent computer vision and agronomic decision-support platform designed for high-throughput seed quality inspection and micro-climate germination forecasting. 

Built using a hybrid **PyTorch + TensorFlow/Keras** architecture, the system coordinates three specialized autonomous agents to verify seed species authenticity, detect physical abnormalities/defects, and calculate precision germination timelines based on local environmental telemetry.

---

## 📸 Overview & Key Capabilities

- **🔍 Automated Species Verification (Agent 1):** Uses a Deep Convolutional Autoencoder to perform real-time reconstruction error analysis (MSE), preventing invalid/non-maize samples from entering downstream classification pipelines.
- **🧪 High-Precision Quality Classification (Agent 2):** Leverages a 3-stage Deep Convolutional Neural Network (CNN) trained on 5,000+ benchmarked seed specimens to classify seed viability (*Good Quality* vs. *Bad Quality*).
- **🌱 Agronomic Decision Support (Agent 3):** Fuses visual predictions with real-time temperature (°C) and relative humidity (RH %) telemetry to forecast germination probability, incubation windows, and targeted crop management advisories.
- **📊 Real-time Dashboard:** Interactive Streamlit web interface with dynamic sensitivity adjustments and real-time metric visualization.

---

## 🏗️ Multi-Agent Architecture

```
                       ┌────────────────────────┐
                       │  Uploaded Seed Image   │
                       └───────────┬────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 🧠 AGENT 1: Species Verification & Anomaly Detection                     │
│    • Architecture: Deep Convolutional Autoencoder (TensorFlow / Keras)   │
│    • Function: Computes Reconstruction MSE against learnt threshold    │
└──────────────────────────┬──────────────────────────────────────────────┘
                           │ 
                           ▼ [Verified Maize Specimen]
┌─────────────────────────────────────────────────────────────────────────┐
│ 🧪 AGENT 2: Seed Viability & Quality Classifier                         │
│    • Architecture: 3-Stage CNN with Dropout & MaxPool (PyTorch)         │
│    • Output: Viability Probability & Binary Classification (Good/Bad)   │
└──────────────────────────┬──────────────────────────────────────────────┘
                           │
                           ▼ [Viability Score + Environment Telemetry]
┌─────────────────────────────────────────────────────────────────────────┐
│ 🌱 AGENT 3: Germination & Agronomic Telemetry Engine                    │
│    • Input: Quality Grade + Temp (°C) + Moisture (% RH)                 │
│    • Output: Germination Window, Expected Date & Agronomic Guidance     │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Model Performance & Benchmarks

The quality classification pipeline underwent evaluation across **5,000 unseen test samples** (2,000 bad seeds / 3,000 good seeds):

| Metric | Benchmark Score |
|---|---|
| **Overall Classification Accuracy** | **85.90%** |
| **Good Seeds - Precision** | **86.58%** |
| **Good Seeds - Recall** | **90.53%** |
| **Bad Seeds - Precision** | **84.76%** |
| **Bad Seeds - Recall** | **78.95%** |
| **ROC-AUC Score** | **0.5549** |

*Detailed benchmark reports, confusion matrices, and ROC curves can be reviewed in [`Test_results/`](file:///c:/Users/Dell/Downloads/Major-Project/Test_results).*

---

## 📁 Repository Structure

```
├── app.py                                 # Core Streamlit Web Application & Pipeline Orchestrator
├── agent1_best_maize_autoencoder.keras   # Pre-trained Keras Autoencoder (Species Verification)
├── best_seed_model.pth                    # Pre-trained PyTorch CNN (Quality Classifier)
├── requirements.txt                       # Production Dependencies Manifest
├── .gitignore                             # Version Control Exclusion Rules
├── .gitattributes                         # Git LFS & Attribute Rules
└── Test_results/                          # Benchmark Metrics & Visual Evaluation Artifacts
    ├── README.md                          # Comprehensive Evaluation Summary
    ├── classification_report.csv          # Per-class Precision, Recall, F1 Scores
    ├── confusion_matrix.png               # Evaluation Heatmap Visualization
    ├── evaluation_metrics.txt             # Raw Performance Output Log
    ├── model_performance.json             # Structured ROC & Metric Data
    └── roc_curve.png                      # Receiver Operating Characteristic Curve Plot
```

---

## 🚀 Quickstart Guide

### Prerequisites

Ensure you have Python 3.9+ installed. Git LFS is recommended for managing model binaries.

```bash
python --version
```

### Installation

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/Vijaykrishna30/Maize-Seed-Verification-Germination-App.git
   cd Maize-Seed-Verification-Germination-App
   ```

2. **Create and Activate a Virtual Environment:**
   - **Linux / macOS:**
     ```bash
     python -m venv .venv
     source .venv/bin/activate
     ```
   - **Windows:**
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Application:**
   ```bash
   streamlit run app.py
   ```
   *The application will open automatically in your browser at `http://localhost:8501`.*

---

## ⚙️ Configuration & Operational Parameters

- **Verification Sensitivity (MSE Threshold):** Adjustable via the sidebar slider (`0.0010` to `0.1000`). Default: `0.0300`. Accommodates field photography variations, background lighting, and phone camera sensor noise.
- **Environmental Parameters:**
  - **Optimal Germination Temperature:** `25.0°C` – `30.0°C`
  - **Optimal Moisture / RH:** `60.0%` – `70.0%`
  - Expected High-Yield Germination Window: **5–7 days** under optimal micro-climate conditions.

---

## 🗺️ Roadmap & Enterprise Extensions

- [ ] **Edge Deployment:** Convert PyTorch & Keras weights to **ONNX** and **TensorFlow Lite (TFLite)** for offline deployment on mobile and handheld agricultural scanners.
- [ ] **IoT Sensor Integration:** Connect MQTT/REST hooks to stream automated soil temperature and humidity data directly from field sensor nodes.
- [ ] **Multi-Crop Expansion:** Extend autoencoder verification & classification heads to soybean, wheat, and rice seed varieties.

---

## 📄 License

This project is released under the [MIT License](LICENSE).

---

## 👨‍💻 Author & Acknowledgments

Engineered as a modern deep learning computer vision framework for agricultural optimization. Built with PyTorch, TensorFlow, and Streamlit. Benchmark methodology inspired by open-source agricultural computer vision research datasets.
