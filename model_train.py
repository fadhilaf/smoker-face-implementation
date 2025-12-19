import os
import numpy as np
import cv2
from mtcnn.mtcnn import MTCNN
from keras_facenet import FaceNet
import tensorflow as tf
import matplotlib.pyplot as plt

#Disable rounding to get better training calculation result
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Dataset folder name
dataset_folder_name = "dataset_full"

# Labeling
train_dirs = {
    "non_perokok": dataset_folder_name + "/training_data/notsmoking",
    "perokok": dataset_folder_name + "/training_data/smoking"
}

val_dirs = {
    "non_perokok": dataset_folder_name + "/validation_data/notsmoking",
    "perokok": dataset_folder_name + "/validation_data/smoking"
}

# Saving MTCNN and FaceNet result to save time
train_encoding_path = "saved_training_face_position_and_embedding.npz"
val_encoding_path = "saved_training_face_position_and_embedding.npz"

# Initialitation MTCNN dan FaceNet
detector = MTCNN()
embedder = FaceNet()

# Function to take the face position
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

    # Take all the images and crop on face area
    all_face = []

    for position, image in zip(all_positions, all_images):
        img = cv2.imread(image)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        x1, x2, y1, y2 = position[0], position[1], position[2], position[3],
        face = img_rgb[y1:y2, x1:x2]
        face_resized = cv2.resize(face, required_size)

        all_face.append(face_resized)

    return all_face, all_labels, all_images, all_embeddings

# Load or generate new face position and embedding
train_face, train_labels, train_images_name, train_embedding = load_or_compute_face(train_encoding_path, train_dirs)
val_face, val_labels, val_images_name, val_embedding = load_or_compute_face(val_encoding_path, val_dirs)


print(f"Total training tokens: {len(train_embedding)}")
print(f"Total validation tokens: {len(val_embedding)}")

X_train = np.array(train_embedding)
y_train = np.array(train_labels)
X_val = np.array(val_embedding)
y_val = np.array(val_labels)

# Define & train model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(512,)),

    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer=tf.keras.optimizers.RMSprop(), loss='binary_crossentropy', metrics=['accuracy'])
history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=24, batch_size=64)
model.summary()

# Save model
model.save("face_dense_last_last_last.h5")

# Plotting accuracy
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy vs Epoch')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('accuracy_plot_last_last_last.png')

# Plotting loss
plt.figure()  # Create a new figure for the loss plot
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss vs Epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig('loss_plot_last_last_last.png')
