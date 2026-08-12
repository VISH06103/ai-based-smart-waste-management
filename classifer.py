import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input

CLASSES = ["Organic", "Plastic", "Recyclable", "Hazardous"]

class WasteClassifier:
    def __init__(self):
        # MobileNetV2 lightweight base model
        base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
        x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
        output = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x)
        self.model = tf.keras.Model(inputs=base.input, outputs=output)

    def classify(self, image_bytes: bytes):
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # OpenCV Denoising and Resizing
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        blurred = cv2.GaussianBlur(img_rgb, (5, 5), 0)
        resized = cv2.resize(blurred, (224, 224))
        
        tensor = preprocess_input(np.expand_dims(resized.astype(np.float32), axis=0))
        preds = self.model.predict(tensor, verbose=0)[0]
        
        idx = int(np.argmax(preds))
        return {
            "category": CLASSES[idx],
            "confidence": float(preds[idx]),
            "probabilities": {CLASSES[i]: float(preds[i]) for i in range(len(CLASSES))}
        }
