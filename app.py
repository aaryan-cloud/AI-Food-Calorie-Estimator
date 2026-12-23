
import streamlit as st
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights
)

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Solanki Calorie Tracker",
    page_icon="🍽️",
    layout="wide"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ANN architecture
class FoodWeightANN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Softplus()
        )

    def forward(self, x):
        return self.network(x)


# Load models
@st.cache_resource
def load_models():

    yolo = YOLO(
        str(BASE_DIR / "models/best.pt")
    )

    weights = EfficientNet_B0_Weights.DEFAULT

    cnn = efficientnet_b0(weights=weights)
    cnn.classifier = nn.Identity()
    cnn = cnn.to(DEVICE)
    cnn.eval()

    preprocess = weights.transforms()

    ann = FoodWeightANN().to(DEVICE)

    state = torch.load(
        BASE_DIR / "models/weight_ann.pth",
        map_location=DEVICE,
        weights_only=True
    )

    # Match the original ANN parameter names
    mapped_state = {}

    for key, value in state.items():
        layer = key.split(".")[-2]
        parameter = key.split(".")[-1]
        mapped_state[f"network.{layer}.{parameter}"] = value

    ann.load_state_dict(mapped_state)
    ann.eval()

    scaler = joblib.load(
        BASE_DIR / "models/feature_scaler.pkl"
    )

    return yolo, cnn, ann, scaler, preprocess


st.title("🍽️ Solanki Calorie Tracker")

st.subheader("Snap. Analyse. Track.")

st.write(
    "AI-powered food recognition and automatic "
    "calorie estimation."
)

with st.spinner("Loading AI models..."):
    yolo, cnn, ann, scaler, preprocess = load_models()


# Nutrition database
nutrition_df = pd.read_csv(
    BASE_DIR / "data/nutrition_database.csv"
)

nutrition_lookup = nutrition_df.set_index(
    "YOLO_Class"
).to_dict(orient="index")


# Weight prediction
def predict_weight(image):

    tensor = preprocess(image)
    tensor = tensor.unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        features = cnn(tensor)

    features = features.cpu().numpy().reshape(1, -1)

    features = scaler.transform(features)

    features = torch.tensor(
        features,
        dtype=torch.float32
    ).to(DEVICE)

    with torch.inference_mode():
        weight = ann(features).item() * 100

    return weight


# Sidebar
st.sidebar.header("Solanki Calorie Tracker")

st.sidebar.success("AI Models Loaded")

st.sidebar.subheader("Supported Foods")

for food in yolo.names.values():
    st.sidebar.write("•", food)

st.sidebar.info(
    "Upload a photograph containing one supported dish."
)


# Image input
source = st.radio(
    "Select image source",
    ["Upload Image", "Use Camera"],
    horizontal=True
)

if source == "Upload Image":

    uploaded = st.file_uploader(
        "Upload food photograph",
        type=["jpg", "jpeg", "png"]
    )

else:

    uploaded = st.camera_input(
        "Capture food photograph"
    )


# Analysis
if uploaded is not None:

    image = Image.open(uploaded).convert("RGB")

    st.image(image, width=400)

    if st.button("Analyse Food", type="primary"):

        with st.spinner("Analysing food..."):

            prediction = yolo.predict(
                source=image,
                conf=0.50,
                imgsz=640,
                device=0 if DEVICE == "cuda" else "cpu",
                verbose=False
            )[0]

            if len(prediction.boxes) == 0:
                st.warning("No supported food detected.")
                st.stop()

            if len(prediction.boxes) != 1:
                st.warning("Please upload a single-dish image.")
                st.stop()

            box = prediction.boxes[0]

            food = prediction.names[int(box.cls.item())]

            confidence = float(box.conf.item()) * 100

            if food not in nutrition_lookup:
                st.warning("Nutrition information unavailable.")
                st.stop()

            weight = predict_weight(image)

            nutrition = nutrition_lookup[food]

            factor = weight / 100

            calories = nutrition["Calories_per_100g"] * factor
            protein = nutrition["Protein_per_100g"] * factor
            carbs = nutrition["Carbs_per_100g"] * factor
            fat = nutrition["Fat_per_100g"] * factor

        st.success(f"Detected Food: {food}")

        st.image(
            prediction.plot()[:, :, ::-1],
            caption="AI Food Detection",
            width=400
        )

        st.subheader("Nutritional Analysis")

        c1, c2, c3 = st.columns(3)

        c1.metric("Calories", f"{calories:.1f} kcal")
        c2.metric("Estimated Weight", f"{weight:.1f} g")
        c3.metric("Detection Confidence", f"{confidence:.1f}%")

        c4, c5, c6 = st.columns(3)

        c4.metric("Protein", f"{protein:.1f} g")
        c5.metric("Carbohydrates", f"{carbs:.1f} g")
        c6.metric("Fat", f"{fat:.1f} g")

        chart = pd.DataFrame({
            "Nutrient": ["Protein", "Carbohydrates", "Fat"],
            "Grams": [protein, carbs, fat]
        })

        st.subheader("Macronutrient Distribution")

        st.bar_chart(chart.set_index("Nutrient"))

st.divider()

st.caption(
    "Solanki Calorie Tracker | AI-Powered Nutrition Analysis"
)

st.caption(
    "All nutritional values are estimates."
)
