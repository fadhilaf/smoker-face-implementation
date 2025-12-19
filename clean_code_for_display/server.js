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
