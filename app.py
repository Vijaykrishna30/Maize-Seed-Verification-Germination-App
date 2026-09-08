import datetime as dt

import numpy as np
import streamlit as st
from PIL import Image

import tensorflow as tf
from keras.utils import img_to_array

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

# =====================================================
# Streamlit config
# =====================================================
st.set_page_config(
    page_title="Multi‑Agent Seed Quality & Germination",
    page_icon="🌽",
    layout="wide",
)

# =============== Hero / header ===============
# Optional small logo on the left
logo_col, _ = st.columns([1, 5])
with logo_col:
    try:
        st.image("maize_hero.gif", width=120)
    except Exception:
        st.empty()

# Full‑width, left‑aligned title & subtitle
st.markdown(
    """
    <div style="text-align: left;">
      <h1 style="margin-bottom:0.2rem;">
        🌽 Deep Learning Framework
      </h1>
      <h3 style="margin-top:0;">
        Seed Quality Assessment & Germination Prediction
      </h3>
      <p style="font-size:1.0rem;">
        This app combines three agents:<br>
        🧠 <b></b>  maize seed verification <br>
        🧪 <b></b>  good vs bad seed quality (CNN)<br>
        🌱 <b></b>  germination guidance using image + environment
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("---")


# =====================================================
# Task-1 : Keras Autoencoder (Maize verification)
# =====================================================
@st.cache_resource
def load_autoencoder():
    model = tf.keras.models.load_model(
        "agent1_best_maize_autoencoder.keras",
        compile=False
    )
    return model

autoencoder = load_autoencoder()

# Default threshold for autoencoder verification
DEFAULT_THRESHOLD = 0.0300


# =====================================================
# Agent‑2 : Seed Quality CNN (PyTorch) – best_seed_model.pth
# =====================================================
class SeedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


@st.cache_resource
def load_quality_model():
    model = SeedCNN()
    model.load_state_dict(
        torch.load("best_seed_model.pth", map_location="cpu")
    )
    model.eval()
    return model


quality_model = load_quality_model()

# =====================================================
# Image transforms (PyTorch)
# =====================================================
torch_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

# =====================================================
# Agent‑3 : Simple germination logic (rule‑based)
# =====================================================
def germination_logic(is_good: bool, temp: float, moisture: float) -> str:
    if is_good:
        if 25 <= temp <= 30 and 60 <= moisture <= 70:
            return (
                "✅ **High germination potential.**\n\n"
                "• Expected germination in **5–7 days**.\n"
                "• Conditions are already close to optimal for maize.\n"
            )
        else:
            return (
                "⚠️ **Moderate germination potential.**\n\n"
                "• Estimated germination: **7–10 days**.\n"
                "• Try to maintain **25–30°C** and **60–70%** moisture "
                "for faster and more uniform germination.\n"
            )
            
    else:
        return (
            "❌ **Seed quality is poor. Germination is unlikely or non‑uniform.**\n\n"
            "Recommended baseline conditions if you still want to test:\n"
            "- Temperature: **≈28°C**\n"
            "- Moisture: **≈65%**\n"
            "Consider selecting a healthier seed for reliable germination."
        )


# =====================================================
# Sidebar – inputs
# =====================================================
# Sidebar branding / animation
st.sidebar.image(
      "https://img.freepik.com/premium-photo/animated-farmer-sowing-seeds-golden-field_1260728-12802.jpg?w=2000",
    caption="Maize crop growth",
    width=220,
)


st.sidebar.header("Input Parameters")

uploaded_image = st.sidebar.file_uploader(
    "Upload seed image",
    type=["jpg", "jpeg", "png"]
)

temperature = st.sidebar.number_input("Temperature (°C)", 10.0, 50.0, 25.0, step=0.5)
moisture = st.sidebar.number_input("Moisture / RH (%)", 20.0, 100.0, 65.0, step=1.0)

verification_threshold = st.sidebar.slider(
    "Verification Threshold (MSE)",
    min_value=0.0010,
    max_value=0.1000,
    value=DEFAULT_THRESHOLD,
    step=0.0010,
    format="%.4f",
    help="Adjust sensitivity for maize seed verification."
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "💡 Use a clear, close‑up image of a **single maize seed** with good lighting."
)

# =====================================================
# Main layout – image + summary
# =====================================================
main_col, info_col = st.columns([2, 1])

with main_col:
    if uploaded_image:
        img_preview = Image.open(uploaded_image).convert("RGB")
        st.image(img_preview, caption="Uploaded Seed Image", width=450)
    else:
        try:
            st.image(
                "sowing_animation.gif",
                caption="Upload a maize seed to begin",
                width=450,
            )
        except Exception:
            st.write("Upload a maize seed image to start the pipeline.")

    run_button = st.button("🚀 Run Multi‑Agent Prediction", use_container_width=True)

with info_col:
    st.markdown("### 🌾 Process Overview")
    st.markdown(
        """
        1. checks if the image is a maize seed.  
        2. evaluates seed quality (good / bad).  
        3. provides germination window and environment tips.
        """
    )
    st.markdown("### 📊 Current Environment")
    st.metric("Temperature (°C)", f"{temperature:.1f}")
    st.metric("Moisture / RH (%)", f"{moisture:.1f}")

st.markdown("---")

# =====================================================
# Multi‑Agent pipeline
# =====================================================
if run_button:
    if not uploaded_image:
        st.warning("Please upload a seed image in the left sidebar.")
        st.stop()

    image = Image.open(uploaded_image).convert("RGB")

    # ----------------  Maize verification ----------------
    st.markdown("## 🧠 Maize Seed Verification")

    img_ae = image.resize((128, 128))
    img_ae = img_to_array(img_ae).astype("float32") / 255.0
    img_ae = np.expand_dims(img_ae, axis=0)

    reconstructed = autoencoder.predict(img_ae, verbose=0)
    mse = float(np.mean((img_ae - reconstructed) ** 2))

    col_a1_1, col_a1_2 = st.columns(2)
    col_a1_1.markdown(f"**Reconstruction Error (MSE):** `{mse:.6f}`")
    col_a1_2.markdown(f"**Verification Threshold:** `{verification_threshold:.4f}`")

    if mse > verification_threshold:
        st.info(
            f"ℹ️ **Verification Note:** Image reconstruction error (`{mse:.6f}`) is above standard threshold (`{verification_threshold:.4f}`). "
            "Proceeding with Quality Classification & Germination Analysis..."
        )
    else:
        st.success("✅ **Maize seed verified**. Passing to Next Stage...")

    st.markdown("---")

    # ---------------- Seed quality ----------------
    st.markdown("## 🧪 Seed Quality Classification")

    img_tensor = torch_transform(image).unsqueeze(0)
    with torch.no_grad():
        output = quality_model(img_tensor)
        probs = F.softmax(output, dim=1)
        conf, pred = torch.max(probs, 1)

    is_good = pred.item() == 1
    label_text = "✅ Good Seed" if is_good else "❌ Bad Seed"

    col_q1, col_q2 = st.columns(2)
    col_q1.markdown(f"**Prediction:** {label_text}")
    col_q2.markdown(f"**Confidence:** `{conf.item() * 100:.2f}%`")

    if not is_good:
        st.error(
            "Seed Verification indicates this is a **bad‑quality seed**.\n\n"
            "Germination may be poor or inconsistent. "
            "You can still read general recommendations below, "
            "but consider using a healthier seed."
        )
    else:
        st.success("✅ **Seed is good quality**. Passing to Next Step...")

    st.markdown("---")

    # ----------------  Germination guidance ----------------
    st.markdown("## 🌱 Germination Prediction & Guidance")

    guidance = germination_logic(is_good, temperature, moisture)
    st.info(guidance)

    # Optional growth animation
    try:
        st.image(
            "maize_growth.gif",
            caption="Illustrative maize growth animation",
            width=450,
        )
    except Exception:
        st.write("Germination guidance is shown above.")

    # Example: simple approximate germination date when seed is good
    if is_good:
        if "5–7 days" in guidance:
            days = 6
        elif "7–10 days" in guidance:
            days = 8
        else:
            days = 9
        germ_date = dt.date.today() + dt.timedelta(days=days)
        st.markdown(
            f"📅 **Approximate germination date:** around **{germ_date.isoformat()}** "
            f"(~{days} days from today)."
        )
        st.markdown("---")
        st.markdown(
            "### ℹ️ Important Note"
        )
        st.info(
            "Predictions provided by this system are **approximate** and intended for guidance only. "
            "Actual germination and seed performance may vary depending on:\n\n"
            "• Soil fertility and nutrient availability\n\n"
            "• Soil type and drainage\n\n"
            "• Irrigation practices\n\n"
            "• Local climate and field conditions\n\n"
            "For best results, ensure proper soil testing and agronomic practices.\n\n"
        )
