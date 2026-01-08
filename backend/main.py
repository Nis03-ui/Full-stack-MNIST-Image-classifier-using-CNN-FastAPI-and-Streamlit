from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.responses import JSONResponse
import tensorflow as tf
import numpy as np
import cv2
import base64
import os

app = FastAPI()

# Load model safely
model_path = os.path.join(os.path.dirname(__file__), "model", "mnist_cnn.h5")
model = tf.keras.models.load_model(model_path)

class ImageData(BaseModel):
    image: str

def preprocess_image(img):
    # Convert to grayscale, resize and normalize
    img = cv2.resize(img, (28,28))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img / 255.0
    img = img.reshape(1,28,28,1)
    return img

@app.post("/predict")
def predict(data: ImageData):
    try:
        # Decode base64
        image_bytes = base64.b64decode(data.image.split(",")[1])
        np_img = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

        processed = preprocess_image(img)
        prediction = model.predict(processed)
        digit = int(np.argmax(prediction))
        confidence = float(np.max(prediction))

        return {"digit": digit, "confidence": confidence}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
