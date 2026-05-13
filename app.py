import streamlit as st
import numpy as np
import cv2
import tensorflow as tf

st.title("🧠 Brain Tumor Detection")

st.write("App loaded successfully")

model = tf.keras.models.load_model("brain_tumor_model.h5")

uploaded_file = st.file_uploader("Upload Image")

if uploaded_file:
    st.write("Image received")

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        st.error("Image error")
    else:
        img = cv2.resize(img, (128, 128))
        img = img / 255.0
        img = np.expand_dims(img, axis=0)

        prediction = model.predict(img)

        st.write(prediction)

        if prediction[0][0] > 0.5:
            st.error("❌ Tumor Detected")
        else:
            st.success("✔ No Tumor Detected")