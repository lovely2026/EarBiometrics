from flask import Flask, render_template, request, jsonify
import numpy as np
import cv2
import pickle
from skimage.io import imread
from skimage.transform import resize

app = Flask(_name_)

# Load the PCA and classifier models
try:
    with open('ear_model.pkl', 'rb') as file:
        model_data = pickle.load(file)

        # Ensure the file format is valid
        if isinstance(model_data, dict):
            pca = model_data['pca']
            classifier = model_data['classifier']
        else:
            raise ValueError("Unexpected format in 'ear_model.pkl'. Expected a dictionary.")
except Exception as e:
    raise RuntimeError(f"Error loading model: {e}")

# Define the target size for the image
TARGET_SIZE = (227, 681)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    try:
        # Read and preprocess the uploaded image
        image = imread(file)
        if image is None:
            return jsonify({'error': 'Error reading image'}), 400

        # Resize and convert to grayscale
        image_resized = resize(image, TARGET_SIZE, anti_aliasing=True)
        if image_resized.ndim == 3:  # Convert RGB to grayscale
            image_resized = cv2.cvtColor((image_resized * 255).astype('uint8'), cv2.COLOR_RGB2GRAY)
        else:
            image_resized = (image_resized * 255).astype('uint8')

        # Flatten the image for PCA
        flattened_image = image_resized.flatten().reshape(1, -1)

        # Transform the image using PCA and predict the label
        image_pca = pca.transform(flattened_image)
        predicted_label = classifier.predict(image_pca)[0]

        return jsonify({'predicted_label': int(predicted_label)})
    except Exception as e:
        return jsonify({'error': f'An error occurred: {str(e)}'}), 500

if _name_ == '_main_':
    app.run(debug=True)
