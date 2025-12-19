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
adhoc_dirs = {
    "non_perokok": "dataset_primer_clean/adhoc_clean",
}

val_face_position_path = "val_face_position_primer_mtcnn_facenet_last.npz"
adhoc_face_position_path = "adhoc_face_position_primer_mtcnn_facenet_last.npz"

# Inisialisasi MTCNN dan FaceNet
detector = MTCNN()

# Function utk ambil posisi wajah saja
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

    #Ambil gambar dan crop gambar di posisi wajah
    all_face = []

    for position, image in zip(all_positions, all_images):
        img = cv2.imread(image)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        x1, x2, y1, y2 = position[0], position[1], position[2], position[3],
        face = img_rgb[y1:y2, x1:x2]
        face_resized = cv2.resize(face, required_size)

        all_face.append(face_resized)

    return all_face, all_labels, all_images

# Load atau generate embedding
val_face, val_labels, val_images_name = load_or_compute_face(val_face_position_path, val_dirs)
adhoc_face, adhoc_labels, adhoc_images_name = load_or_compute_face(adhoc_face_position_path, adhoc_dirs)

print(f"Total validation faces: {len(val_face)}")

X_val = np.array(val_face)
y_val = np.array(val_labels)

print(X_val.shape)
print(y_val)


## =========== BAGIAN PENGGABUNGAN FACENET DAN MODEL CLASSIFIER
embedder = FaceNet()
facenet_model = embedder.model

MODEL_PATH = "face_classification_saveable8_mtcnn_facenet2_10_epoch_clean.h5" #for clean model
if os.path.exists(MODEL_PATH):
    classifier_model = load_model(MODEL_PATH)
    print("Model loaded successfully.")
else:
    raise FileNotFoundError("Model not found.")

# Take facenet output and reshape
embedding_input = facenet_model.output  # shape: (None, 512)
reshaped_embedding = layers.Reshape((512, 1))(embedding_input)

# Pass to classifier
final_output = classifier_model(reshaped_embedding)

# Build combined model
combined_model = Model(inputs=facenet_model.input, outputs=final_output)

conv_layer_name = "Block8_6_Conv2d_1x1"
def get_gradcam_heatmap(image_input, model, layer_name):
    grad_model = Model(
        inputs=model.input,
        outputs=[
            model.get_layer(layer_name).output,
            model.output
        ]
    )

    with tf.GradientTape() as tape:
        resized_image = cv2.resize(image_input, (160, 160))
        normalized_image = (np.float32(resized_image) - 127.5) / 127.5

        x = np.float32(normalized_image)

        conv_outputs, prediction = grad_model( tf.expand_dims(x, 0), training=False)

        loss = prediction[:, 0]

    # Do backpropagation to compute the gradient with the loss result with respect to conv_outputs
    grads = tape.gradient(loss, conv_outputs)

    # Global average pooling of all channels (count mean totaling all the pixel gradient for every channel)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))


    # Multiply the conv layer channels with the gradient channels, then sum it all
    gradient_heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs[0]), axis=-1) #[ 0] = just 1st batch

    gradient_heatmap = tf.maximum(gradient_heatmap, 0) # ReLU
    gradient_heatmap /= tf.reduce_max(gradient_heatmap) #  and normalize the heatmap value

    return gradient_heatmap.numpy()

def get_model_prediction(image_input, embedder, classifier_model):
    embedding = embedder.embeddings([image_input])[0]  # output shape (512,)

    face_embedding = np.array(embedding).reshape(1,512,1)
    classifier_prediction = classifier_model.predict(face_embedding)
    print(f"Prediction processed:")

    return classifier_prediction[0][0]

def show_heatmap_with_colorbar(heatmap, original_img):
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


# ========= RUN SECTION ================
# folder_name = "gradcam_small/"
# folder_name = "gradcam_small_clean/" #for clean dataset model
folder_name = "gradcam_small_clean_last/" #for clean dataset model last try #temporary just delete this and use the line up above
# folder_name = "gradcam_small_test/" #for test

for i in range(len(val_labels)):
    original_img = val_face[i]
    output_path= folder_name + val_images_name[i].split('/')[-1]

    print("No " + str(i) + ". processing gradcam for " + output_path)
    heatmap = get_gradcam_heatmap(original_img, combined_model, conv_layer_name)
    show_heatmap_with_colorbar(heatmap, original_img)
    print("> No " + str(i) + " finished")


for i in range(len(adhoc_labels)):
    original_img = adhoc_face[i]
    output_path= folder_name + adhoc_images_name[i].split('/')[-1]

    print("No " + str(i) + ". processing gradcam for " + output_path)
    heatmap = get_gradcam_heatmap(original_img, combined_model, conv_layer_name)
    show_heatmap_with_colorbar(heatmap, original_img)
    print("> No " + str(i) + " finished")

print("Done")