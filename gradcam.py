import os
import numpy as np
import cv2
from mtcnn.mtcnn import MTCNN
from keras_facenet import FaceNet
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import load_model, Model
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

#Disable rounding to get better training calculation result
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# lokasi dataset
val_dirs = {
    "non_perokok": "dataset_primer_clean/validation_data/non_perokok",
    "perokok": "dataset_primer_clean/validation_data/perokok"
}

# Saving the face position and embedding to save time
val_face_position_path = "validation_face_position_and_embedding_small.npz"

# Initialitation MTCNN dan FaceNet
detector = MTCNN()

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

def load_images_from_folder_and_get_face_position(folder, label):
    positions = []
    images = []
    labels = []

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
            print(f"Processed: {filename}")
        else:
            print(f"Skipped: {filename}")

    return positions, images, labels

def load_or_compute_face(encoding_path, data_dirs, required_size=(160,160)):
    all_positions, all_images, all_labels = [], [], []
    if os.path.exists(encoding_path):
        print(f"Loading saved encodings from {encoding_path}")
        data = np.load(encoding_path, allow_pickle=True)

        all_positions, all_images, all_labels = data["positions"], data["images"], data["labels"]

    else:
        print(f"No saved encodings found. Computing encodings...")

        for label, path in data_dirs.items():
            positions, images, labels = load_images_from_folder_and_get_face_position(path, 0 if label == "non_perokok" else 1)
            all_positions.extend(positions)
            all_images.extend(images)
            all_labels.extend(labels)

        np.savez(encoding_path, positions=np.array(all_positions), images=np.array(all_images), labels=np.array(all_labels))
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

    return all_face, all_labels, all_images

# Load or generate new face position and embedding
val_face, val_labels, val_images_name = load_or_compute_face(val_face_position_path, val_dirs)

print(f"Total validation faces: {len(val_face)}")

X_val = np.array(val_face)
y_val = np.array(val_labels)

print(X_val.shape)
print(y_val)


## =========== BAGIAN PENGGABUNGAN FACENET DAN MODEL CLASSIFIER
embedder = FaceNet()
facenet_model = embedder.model

# Saved transfer learning model
MODEL_PATH = "final_model.h5" #for clean model
if os.path.exists(MODEL_PATH):
    classifier_model = load_model(MODEL_PATH)
    print("Model loaded successfully.")
else:
    raise FileNotFoundError("Model not found.")

## =========== BAGIAN FACENET

# Ini bagian yang salah, di train dan confusion matrix kita pakai .embeddings tapi disini pake .predict
# fungsi .embeddings itu ini penjelasannya:
    # def embeddings(self, images):
    #     """Compute embeddings for a set of images.
    #
    #     Args:
    #         images: A list of images (cropped faces)
    #
    #     Returns:
    #         Embeddings of shape (N, K) where N is the
    #         number of cropepd faces and K is the dimensionality
    #         of the selected model.
    #     """
    #     s = self.metadata['image_size'] #dari debugging nilainya 160
    #     images = [cv2.resize(image, (s, s)) for image in images]
    #     X = np.float32([self._normalize(image) for image in images])
    #     embeddings = self.model.predict(X)
    #     return embeddings

    # def _normalize(self, image):
    #     if self.metadata['fixed_image_standardization']: #dari debug nilainy True
    #         return (np.float32(image) - 127.5) / 127.5
    #     else:
    #         mean = np.mean(image)
    #         std = np.std(image)
    #         std_adj = np.maximum(std, 1.0/np.sqrt(image.size))
    #         y = np.multiply(np.subtract(image, mean), 1/std_adj)
    #         return y

# Take facenet output and reshape
embedding_input = facenet_model.output  # shape: (None, 512)
reshaped_embedding = layers.Reshape((512, 1))(embedding_input)

# Pass to classifier
final_output = classifier_model(reshaped_embedding)

# Build combined model
combined_model = Model(inputs=facenet_model.input, outputs=final_output)

# Choose a conv layer to base Grad-CAM on
# Untuk print seluruh layer facenet dan memilih layer mana yang akan dilihat
# for i, layer in enumerate(combined_model.layers):
#     print(i, layer.name)

conv_layer_name = "Block8_6_Conv2d_1x1"

## =========== BAGIAN TRAINING FACENET & ADDED LAYERS END

## =========================== BAGIAN GRADCAM ====================

def get_gradcam_heatmap(image_input, model, layer_name):
    grad_model = Model(
        inputs=model.input,
        outputs=[
            model.get_layer(layer_name).output,
            model.output
        ]
    )

    with tf.GradientTape() as tape:
        #Previous mistake, langsung masukin masukin ke .predict
        # conv_outputs, prediction = grad_model(tf.expand_dims(image_input, 0))

        ##normalize option 1
        # Fix do the prewhitening like .embeddings do
        resized_image = cv2.resize(image_input, (160, 160))
        #nnormalize
        normalized_image = (np.float32(resized_image) - 127.5) / 127.5

        ##normalize option 2
        # mean = np.mean(resized_image)
        # std = np.std(resized_image)
        # std_adj = np.maximum(std, 1.0 / np.sqrt(resized_image.size))
        # normalized_image = np.multiply(np.subtract(resized_image, mean), 1 / std_adj)

        x = np.float32(normalized_image)

        conv_outputs, prediction = grad_model(tf.expand_dims(x, 0), training=False)

        # Untuk influence toward it predicting smoker
        loss = prediction[:, 0]  # or use 0.5 - pred if interested in "negative" class

    # Do backpropagation to comput the gradient in respect to the loss result
    grads = tape.gradient(loss, conv_outputs)

    # Global average pooling of gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight conv output channels by importance
    conv_outputs = conv_outputs[0]  # remove batch dim
    gradient_heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)

    # ReLU and normalize
    gradient_heatmap = tf.maximum(gradient_heatmap, 0)
    gradient_heatmap /= tf.reduce_max(gradient_heatmap)

    return gradient_heatmap.numpy(), prediction[:, 0][0]

def get_model_prediction(image_input, embedder, classifier_model):
    embedding = embedder.embeddings([image_input])[0]  # output shape (512,)

    face_embedding = np.array(embedding).reshape(1,512,1)
    classifier_prediction = classifier_model.predict(face_embedding)
    print(f"Prediction processed:")

    return classifier_prediction[0][0]

def show_heatmap_with_colorbar(heatmap, original_img, label, prediction, output_path="gradcam_with_colorbar.png"):
    # Resize gradient heatmap to image size
    heatmap_resized = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))

    # Apply colormap
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    # Convert original image if needed
    if original_img.max() <= 1.0:
        original_img = np.uint8(255 * original_img)

    # Overlay gradient heatmap on image
    overlay = cv2.addWeighted(original_img, 0.6, heatmap_colored, 0.4, 0)
    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    # Create figure and axes
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(overlay_rgb)
    ax.axis('off')

    # Create colorbar
    norm = Normalize(vmin=0.0, vmax=1.0)
    sm = plt.cm.ScalarMappable(cmap='jet', norm=norm)
    sm.set_array([])  # Needed only for older Matplotlib

    cbar = fig.colorbar(sm, ax=ax, shrink=0.7)
    cbar.set_label("Kontribusi", rotation=270, labelpad=15)

    # Add text below the plot
    label_string = f"Image label: {'perokok' if label == 1 else 'non perokok'} ({label}), "
    prediction_string = f"prediction: {'perokok' if prediction > 0.5 else 'non perokok'} ({prediction:.2f})"

    fig.text(0.5, 0.05,  label_string + prediction_string, ha='center', fontsize=14)

    # Save to file
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0.1, dpi=300)
    plt.close()

    # Or just show it
    # plt.show()

# ========= RUN SECTION ================
folder_name = "gradcam_result/"

for i in range(len(val_labels)):
    original_img = val_face[i]
    output_path= folder_name + val_images_name[i].split('/')[-1]

    print("No " + str(i) + ". processing gradcam for " + output_path)
    heatmap, prediction = get_gradcam_heatmap(original_img, combined_model, conv_layer_name)
    show_heatmap_with_colorbar(heatmap, original_img, val_labels[i], prediction, output_path)
    print("> No " + str(i) + " finished")

print("Done")