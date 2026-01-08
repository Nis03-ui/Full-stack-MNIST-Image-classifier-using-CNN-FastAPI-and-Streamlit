import streamlit as st
import requests
import cv2
import numpy as np
import base64
from streamlit_drawable_canvas import st_canvas

st.title("✍️ Handwritten Digit Recognition")

# Canvas
canvas = st_canvas(
    fill_color="black",
    stroke_width=15,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas"
)

if st.button("Predict"):
    if canvas.image_data is not None:
        # Convert canvas to uint8
        img = canvas.image_data.astype(np.uint8)

        # Encode as PNG and then base64
        _, buffer = cv2.imencode(".png", img)
        image_base64 = "data:image/png;base64," + base64.b64encode(buffer).decode()

        try:
            response = requests.post(
                "http://127.0.0.1:8000/predict",
                json={"image": image_base64}
            )

            if response.status_code == 200:
                result = response.json()
                st.success(f"Predicted Digit: {result['digit']}")
                st.info(f"Confidence: {result['confidence']:.2f}")
            else:
                st.error(f"Backend Error {response.status_code}")
                st.text(response.text)

        except Exception as e:
            st.error(f"Request Failed: {e}")
