import os
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import cv2
from mtcnn.mtcnn import MTCNN
from keras_facenet import FaceNet

#Disable rounding to get better training calculation result
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# lokasi dataset
dataset_folder_name = "dataset_small"

val_dirs = {
    "non_perokok": dataset_folder_name + "/validation_data/non_perokok",
    "perokok": dataset_folder_name + "/validation_data/perokok"
}

# Saving the face position and embedding to save time
val_face_position_path = "validation_face_position_and_embedding_small.npz"

MODEL_PATH = "final_model.h5"

model = load_model(MODEL_PATH)

# Initialitation MTCNN dan FaceNet
detector = MTCNN()
embedder = FaceNet()

# Function to take face position from image
def extract_face_position(image_path):
    img = cv2.imread(image_path)
    if img is None:
      raise ValueError(f"Image not found or couldn't be read: {image_path}")

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = detector.detect_faces(img_rgb)

    if not results:
        print(f"No face detected in {image_path}")
        return None
    else:
        print("Found face in image")

    #ambil wajah pertama yang terdeteksi
    x1, y1, width, height = results[0]['box']
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = x1 + width, y1 + height

    face_position_tuple = ((x1, x2, y1, y2), image_path)

    return face_position_tuple

def load_images_from_folder_and_get_face_position(folder, label, required_size):
    positions = []
    images = []
    labels = []
    embeddings = []

    for filename in os.listdir(folder):
        file_path = os.path.join(folder, filename)

        try:
            face = extract_face_position(file_path)
        except ValueError as e:
            print(f"Error processing {filename}: {e}")
            continue

        if face is not None:
            # face shape: (160, 160, 3)
            positions.append(face[0])
            images.append(face[1])
            labels.append(label)

            #For embeddings
            img = cv2.imread(face[1])
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            position = face[0]
            x1, x2, y1, y2 = position[0], position[1], position[2], position[3],
            face = img_rgb[y1:y2, x1:x2]

            embedding = embedder.embeddings([face])[0]
            embeddings.append(embedding)

            print(f"Processed: {filename}")
        else:
            print(f"Skipped: {filename}")

    return positions, images, labels, embeddings

def load_or_compute_face(encoding_path, data_dirs, required_size=(160,160)):
    all_positions, all_images, all_labels, all_embeddings = [], [], [], []
    if os.path.exists(encoding_path):
        print(f"Loading saved encodings from {encoding_path}")
        data = np.load(encoding_path, allow_pickle=True)

        all_positions, all_images, all_labels, all_embeddings = data["positions"], data["images"], data["labels"], data["embeddings"]

    else:
        print(f"No saved encodings found. Computing encodings...")

        for label, path in data_dirs.items():
            positions, images, labels, embeddings = load_images_from_folder_and_get_face_position(
                path,
                0 if label == "non_perokok" else 1,
                required_size
            )
            all_positions.extend(positions)
            all_images.extend(images)
            all_labels.extend(labels)
            all_embeddings.extend(embeddings)

        np.savez(encoding_path,
                 positions=np.array(all_positions),
                 images=np.array(all_images),
                 labels=np.array(all_labels),
                 embeddings=np.array(all_embeddings))
        print(f"face_position saved to {encoding_path}")

    #Ambil gambar dan crop gambar di posisi wajah
    all_face = []

    for position, image in zip(all_positions, all_images):
        img = cv2.imread(image)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        x1, x2, y1, y2 = position[0], position[1], position[2], position[3],
        face = img_rgb[y1:y2, x1:x2]
        face_resized = cv2.resize(face, required_size)

        all_face.append(face_resized)

    return all_face, all_labels, all_images, all_embeddings

def predicts(embeddings, labels):
    #load gambar dan menghasilkan face encoding utk 1 folder/kategori

    y_true0 = []
    y_pred0 = []
    y_true1 = []
    y_pred1 = []
    fp = 0
    fn = 0
    tp = 0
    tn = 0

    for embedding, label in zip(embeddings, labels):
        y_true = label

        prediction = model.predict(np.array(embedding).reshape(1,512,1))

        y_pred = 1 if prediction[0][0] > 0.5 else 0
        #treshold up
        # y_pred = 1 if prediction[0][0] > 0.6 else 0

        if label == 0:
            y_true0.append(y_true)
            y_pred0.append(y_pred)

            if y_pred == 0:
                tn += 1
            else:
                fp += 1

        elif label == 1:
            y_true1.append(y_true)
            y_pred1.append(y_pred)

            if y_pred == 1:
                tp += 1
            else:
                fn += 1

    return y_true0, y_pred0, y_true1, y_pred1, fp, fn, tp, tn


# Load or generate new face position and embedding
val_face, val_labels, val_images_name, val_embedding = load_or_compute_face(val_encoding_path, val_dirs)

y_true0, y_pred0, y_true1, y_pred1, fp, fn, tp, tn = predicts(val_embedding, val_labels)

print(fp, fn, tp, tn)

# Create and display confusion matrix
cm = confusion_matrix(y_true0 + y_true1, y_pred0 + y_pred1)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["non perokok", "perokok"])
disp.plot()
plt.show()
