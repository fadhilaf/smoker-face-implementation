import os
import numpy as np
import cv2
from mtcnn.mtcnn import MTCNN
from keras_facenet import FaceNet
import tensorflow as tf
import matplotlib.pyplot as plt

#Disable rounding to get better training calculation result
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# lokasi dataset
train_dirs = {
    "non_perokok": "dataset_primer_clean/training_data/non_perokok",
    "perokok": "dataset_primer_clean/training_data/perokok"
}

val_dirs = {"non_perokok": "dataset_primer_clean/validation_data/non_perokok", "perokok": "dataset_primer_clean/validation_data/perokok"}

train_encoding_path = "train_encodings_primer_mtcnn_facenet.npz"
val_encoding_path = "val_encodings_primer_mtcnn_facenet.npz"

# Inisialisasi MTCNN dan FaceNet
detector = MTCNN()
embedder = FaceNet()

def extract_face(image_path, required_size=(160, 160)):
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = detector.detect_faces(img_rgb)

    if not results:
        print(f"No face detected in {image_path}")
        return None
    else:
        print("Found face in image")

    # ambil wajah pertama
    x1, y1, width, height = results[0]['box']
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = x1 + width, y1 + height

    face = img_rgb[y1:y2, x1:x2]
    face_resized = cv2.resize(face, required_size)

    return face_resized

def load_images_from_folder(folder, label):
    embeddings = []
    labels = []

    for filename in os.listdir(folder):
        file_path = os.path.join(folder, filename)
        face = extract_face(file_path)

        if face is not None:
            # face shape: (160, 160, 3)
            embedding = embedder.embeddings([face])[0]  # output shape (512,)
            embeddings.append(embedding)
            labels.append(label)
            print(f"Processed: {filename}")
        else:
            print(f"Skipped: {filename}")

    return embeddings, labels

def load_or_compute_encodings(encoding_path, data_dirs):
    if os.path.exists(encoding_path):
        print(f"Loading saved encodings from {encoding_path}")
        data = np.load(encoding_path, allow_pickle=True)
        return data["tokens"], data["labels"]

    print(f"No saved encodings found. Computing encodings...")
    all_tokens, all_labels = [], []

    for label, path in data_dirs.items():
        tokens, labels = load_images_from_folder(path, 0 if label == "non_perokok" else 1)
        all_tokens.extend(tokens)
        all_labels.extend(labels)

    np.savez(encoding_path, tokens=np.array(all_tokens), labels=np.array(all_labels))
    print(f"Encodings saved to {encoding_path}")
    return all_tokens, all_labels


# Load atau generate embedding
train_tokens, train_labels = load_or_compute_encodings(train_encoding_path, train_dirs)
val_tokens, val_labels = load_or_compute_encodings(val_encoding_path, val_dirs)

print(f"Total training tokens: {len(train_tokens)}")
print(f"Total validation tokens: {len(val_tokens)}")

X_train = np.array(train_tokens)
y_train = np.array(train_labels)
X_val = np.array(val_tokens)
y_val = np.array(val_labels)

print(X_train.shape)
print(y_train)

# reshape untuk Conv1D input (samples, timesteps, channels)
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_val = X_val.reshape(X_val.shape[0], X_val.shape[1], 1)

# Define & train model
model = tf.keras.Sequential([
    tf.keras.layers.Conv1D(32, 3, activation='relu', input_shape=(512, 1)),
    tf.keras.layers.MaxPooling1D(2),

    tf.keras.layers.Conv1D(64, 3, activation='relu'),
    tf.keras.layers.MaxPooling1D(2),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer=tf.keras.optimizers.Adam(), loss='binary_crossentropy', metrics=['accuracy'])
history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=10, batch_size=16)
model.summary()

# Save model
model.save("face_classification_saveable8_mtcnn_facenet2_10_epoch_clean.h5")

# Plotting accuracy
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy vs Epoch')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('accuracy_plot_10_epoch_clean.png')

# Plotting loss
plt.figure()  # Create a new figure for the loss plot
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss vs Epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig('loss_plot_10_epoch_clean.png')