import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Load model
model = load_model("../models/mobilenetv2_best.h5")

class_names = ['closed','no_yawn','open','yawn']

def predict_image(image):

    image = cv2.resize(image, (224,224))
    image = image / 255.0
    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image)
    class_index = np.argmax(prediction)

    return class_names[class_index]

st.title("Driver Drowsiness Detection 🚗")

uploaded_file = st.file_uploader("Upload Driver Image")

if uploaded_file is not None:

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    st.image(image, channels="BGR")

    label = predict_image(image)

    st.subheader("Prediction: " + label)

    # Decision fusion logic
    if label in ["open","no_yawn"]:
        stage = "Alert"
    elif label == "yawn":
        stage = "Mild Fatigue"
    else:
        stage = "Severe Fatigue"

    st.success("Fatigue Stage: " + stage)