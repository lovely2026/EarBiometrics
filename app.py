from flask import Flask, render_template, request, redirect, url_for, flash
import cv2
import os
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from skimage.feature import local_binary_pattern

app = Flask(__name__)
app.secret_key = 'your_secret_key'

# Preprocess and detect ear in the image using Haar Cascade
def detect_ear(image):
    ear_cascade = cv2.CascadeClassifier('haarcascade_mcs_leftear.xml')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ears = ear_cascade.detectMultiScale(gray, 1.1, 5)
    for (x, y, w, h) in ears:
        ear_roi = gray[y:y + h, x:x + w]
        ear_roi = cv2.resize(ear_roi, (100, 100))  # Resize the detected ear
        ear_roi = preprocess_image(ear_roi)  # Preprocess the detected ear
        return ear_roi
    return None

# Preprocess image (histogram equalization + LBP features)
def preprocess_image(img):
    img = cv2.equalizeHist(img)  # Apply histogram equalization
    lbp = local_binary_pattern(img, P=8, R=1, method='uniform')  # LBP features
    return lbp.flatten()  # Flatten into a feature vector

# Load KNN model and training data
def load_knn_model():
    knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean', weights='distance')

    # Load and preprocess the dataset (same as in the KNN model script)
    folder_path = 'path_to_ear_images'  # Replace with your dataset path
    images, labels = load_images_from_folder(folder_path)
    X = preprocess_data(images)

    # Split and scale the data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    knn.fit(X_scaled, labels)
    return knn, scaler

# Load images from the dataset
def load_images_from_folder(folder_path):
    images = []
    labels = []
    for label in range(13):  # Assuming 13 classes
        class_folder = os.path.join(folder_path, str(label))
        for filename in os.listdir(class_folder):
            img_path = os.path.join(class_folder, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (100, 100))
            if img is not None:
                img = preprocess_image(img)
                images.append(img)
                labels.append(label)
    return np.array(images), np.array(labels)

# Preprocess dataset and flatten the images
def preprocess_data(images):
    return images  # Images are already flattened in preprocess_image()

# Initialize the KNN model
knn_model, scaler = load_knn_model()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    if 'file' not in request.files:
        flash('No file part')
        return redirect(request.url)

    file = request.files['file']

    if file.filename == '':
        flash('No selected file')
        return redirect(request.url)

    if file:
        # Save the uploaded image
        img_path = os.path.join('static/uploads', file.filename)
        file.save(img_path)

        # Detect ear from uploaded image
        img = cv2.imread(img_path)
        detected_ear = detect_ear(img)

        if detected_ear is not None:
            detected_ear_scaled = scaler.transform([detected_ear])  # Scale the features
            prediction = knn_model.predict(detected_ear_scaled)  # Make prediction
            return render_template('result.html', prediction=int(prediction[0]), img_path=img_path)
        else:
            flash('No ear detected in the image!')
            return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)
