from flask import Flask, request, jsonify
import numpy as np
import os
from tensorflow.keras.models import load_model
import cv2
from mtcnn.mtcnn import MTCNN
from keras_facenet import FaceNet

html = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Klasifikasi Wajah Perokok</title>
</head>
<body>
    <h2>Klasifikasi Wajah Perokok</h2>
    <form id="uploadForm" enctype="multipart/form-data">
        <input type="file" id="fileInput" name="file" accept="image/*" required>
        <button type="submit">Upload</button>
    </form>
    <p id="result"></p>

    <div>
        <h3>Gambar yang diupload:</h3>
        <img id="uploadedImage" style="max-width: 500px; display: none;" />
    </div>
    <div id="croppedFacesContainer"  style="display: flex; flex-wrap: wrap; gap: 10px;">
    </div>

    <script>
        document.getElementById("uploadForm").addEventListener("submit", function(event) {
            event.preventDefault();

            const resultText = document.getElementById("result");
            const fileInput = document.getElementById("fileInput");
            const file = fileInput.files[0];

            if (!file) {
                resultText.innerText = "Error: Silahkan pilih gambar terlebih dahulu!";
                return;
            }

            resultText.innerText = "Loading... (sedang memprediksi)";

            const formData = new FormData();
            formData.append("file", file);

            const uploadedImage = document.getElementById("uploadedImage");
            uploadedImage.src = URL.createObjectURL(file);
            uploadedImage.style.display = "block";

            uploadedImage.onload = () => {
                fetch("http://127.0.0.1:5000/predict", {
                    method: "POST",
                    body: formData
                })
                .then(response => response.json())
                .then(data => {
                    if (data.error != undefined) {
                        resultText.innerText = "Error: " + data.error;
                    } else {
                        const croppedFacesContainer = document.getElementById("croppedFacesContainer");
                        croppedFacesContainer.innerHTML = "<h3>Wajah yang terdeteksi:</h3>"; 

                        const lines = [];

                        data.forEach((prediction, idx) => {
                            const [x, y, w, h] = prediction.face;
                            
                            const canvas = document.createElement("canvas");
                            canvas.width = w;
                            canvas.height = h;

                            //html canvas 2d context memasukkan gambar yg dicrop
                            const ctx = canvas.getContext("2d");
                            ctx.drawImage(uploadedImage, x, y, w, h, 0, 0, w, h);

                            const faceImg = document.createElement("img");
                            faceImg.src = canvas.toDataURL();
                            faceImg.alt = `Face ${idx + 1}`;
                            faceImg.style = "margin:5px; max-width: 150px; border:1px solid #333;";

                            // Container div untuk wajah hasil crop dan text prediksi
                            const faceContainer = document.createElement("div");
                            faceContainer.style.textAlign = "center"; // Center the text below image
                            faceContainer.style.margin = "10px";

                            faceContainer.appendChild(faceImg);

                            // Text prediksi
                            const faceText = document.createElement("p");
                            faceText.innerText = `Wajah ${idx + 1}: ${prediction.prediction} (Confidence: ${prediction.confidence})`;
                            faceText.style.marginTop = "5px";
                            
                            faceContainer.appendChild(faceText);
                            
                            if (prediction.prediction === "perokok") {
                                faceContainer.style.background = "linear-gradient(to right, #d2b48c, #a0522d)";
                                faceContainer.style.color = "white";
                                faceContainer.style.padding = "4px 8px";
                                faceContainer.style.borderRadius = "4px"; 
                            }

                            // Masukkan container wajah crop dan text prediksi ke container utama
                            croppedFacesContainer.appendChild(faceContainer);
                        });

                        resultText.innerText = "Prediksi berhasil, hasil ada di bawah";
                    }
                })
                .catch(error => {
                    resultText.innerText = "Error: " + error.message;
                });
            };
        });
    </script>
</body>

</html>
"""

#Disable rounding to get better prediction calculation result
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Load model
MODEL_PATH = "final_model.h5"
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
