import streamlit as st
import numpy as np
from PIL import Image
import onnxruntime as ort

# Load ONNX model
session = ort.InferenceSession("model.onnx")

input_name = session.get_inputs()[0].name

class_names = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

st.title("🍅 Tomato Leaf Disease Prediction")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img)

    img = img.resize((224, 224))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = session.run(None, {input_name: img_array})[0]

    predicted_class = class_names[np.argmax(pred)]
    confidence = np.max(pred)

    st.success(f"{predicted_class}")
    st.write(f"Confidence: {confidence:.2f}")
