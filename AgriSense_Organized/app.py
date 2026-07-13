from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import io

app = Flask(__name__)
CORS(app)

print("Loading model...")
model = tf.keras.models.load_model('agrisense_model.h5')

with open('class_names.json', 'r') as f:
    CLASS_NAMES = json.load(f)

print(f"Model loaded! {len(CLASS_NAMES)} classes ready.")

pesticide_map = {
    "Tomato___Early_blight": {"pesticide": "Mancozeb", "dosage": "2g/litre", "freq": "Every 7 days"},
    "Tomato___Late_blight": {"pesticide": "Metalaxyl+Mancozeb", "dosage": "2.5g/litre", "freq": "Every 5 days"},
    "Tomato___healthy": {"pesticide": "None needed", "dosage": "—", "freq": "—"},
    "Potato___Early_blight": {"pesticide": "Azoxystrobin", "dosage": "1ml/litre", "freq": "Every 10 days"},
    "Potato___Late_blight": {"pesticide": "Chlorothalonil", "dosage": "2ml/litre", "freq": "Every 7 days"},
    "Potato___healthy": {"pesticide": "None needed", "dosage": "—", "freq": "—"},
    "Corn_(maize)___Common_rust_": {"pesticide": "Propiconazole", "dosage": "1ml/litre", "freq": "Every 10 days"},
    "Corn_(maize)___healthy": {"pesticide": "None needed", "dosage": "—", "freq": "—"},
    "Strawberry___Leaf_scorch": {"pesticide": "Myclobutanil or Captan", "dosage": "1.5ml/litre", "freq": "Every 10 days"},
    "Strawberry___healthy": {"pesticide": "None needed", "dosage": "—", "freq": "—"},
    "Apple___Apple_scab": {"pesticide": "Captan", "dosage": "2g/litre", "freq": "Every 7 days"},
    "Apple___healthy": {"pesticide": "None needed", "dosage": "—", "freq": "—"},
    "Grape___Black_rot": {"pesticide": "Mancozeb", "dosage": "2g/litre", "freq": "Every 7 days"},
    "Grape___healthy": {"pesticide": "None needed", "dosage": "—", "freq": "—"},
}

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    img = Image.open(io.BytesIO(file.read())).convert('RGB')
    img = img.resize((224, 224))
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(
        np.array(img, dtype=np.float32)
    )
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    class_idx = np.argmax(predictions[0])
    class_name = CLASS_NAMES[class_idx]
    confidence = float(predictions[0][class_idx] * 100)

    suggestion = pesticide_map.get(class_name, {
        "pesticide": "Consult agricultural expert",
        "dosage": "—",
        "freq": "—"
    })

    return jsonify({
        "disease": class_name,
        "confidence": round(confidence, 2),
        "pesticide": suggestion["pesticide"],
        "dosage": suggestion["dosage"],
        "frequency": suggestion["freq"]
    })

from flask import Flask, request, jsonify, render_template

@app.route('/')
def home():
    return render_template("index.html")
import os

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)