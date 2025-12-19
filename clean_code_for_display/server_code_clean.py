from flask import Flask, request, jsonify
import numpy as np
import os
from tensorflow.keras.models import load_model
import cv2
from mtcnn.mtcnn import MTCNN
from keras_facenet import FaceNet

html = "server.html"

#Disable rounding to get better prediction calculation result
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Load model
MODEL_PATH = "../saved_model/face_classification_saveable8_mtcnn_facenet2_10_epoch_clean_dense.h5"
if os.path.exists(MODEL_PATH):
    model = load_model(MODEL_PATH)
    print("Model loaded successfully.")
else:
    raise FileNotFoundError("Model not found.")

detector = MTCNN()
embedder = FaceNet()

app = Flask(__name__)


@app.route("/")
def upload_page():
    return html

@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]

    file_bytes = file.read()  # File buffer
    np_arr = np.frombuffer(file_bytes, np.uint8) # Convert to np.array
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR) # Decode image
    detected_faces = detector.detect_faces(img) # Detector from MTCNN model

    if not detected_faces:
        return jsonify({"error": "Tidak ditemukan wajah pada gambar"}), 400

    faces = []
    for detected_face in detected_faces:
        x1, y1, width, height = detected_face['box']
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = x1 + width, y1 + height

        face = img[y1:y2, x1:x2]
        face_resized = cv2.resize(face, (160, 160))
        faces.append(face_resized)

    embeddings = embedder.embeddings(faces)  # Embedder from FaceNet model

    face_embeddings = np.array(embeddings).reshape(len(embeddings),512,1)
    predictions = model.predict(face_embeddings) # Predict smoker or not

    response = []
    for i in range(len(predictions)):
        label = "perokok" if predictions[i][0] > 0.5 else "bukan perokok"
        response.append({
            "prediction": label,
            "confidence": round(float(predictions[i][0]),3),
            "face": detected_faces[i]['box']
        })

    return jsonify(response)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
