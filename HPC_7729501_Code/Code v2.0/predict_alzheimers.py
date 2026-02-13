import os
import cv2
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from flask import Flask, request, render_template

app = Flask(__name__)

# Define class labels (assumed from your training setup)
class_names = ['MildDemented', 'ModerateDemented', 'NonDemented', 'VeryMildDemented']

# Load pre-trained models from the file tree
try:
    dt_model = joblib.load(os.path.join('Code', 'best_dt_model.pkl'))
    rf_model = joblib.load(os.path.join('Code', 'best_rf_model.pkl'))
    ann_model = load_model(os.path.join('Code', 'best_ann_model.h5'))
    cnn_model = load_model(os.path.join('Code', 'best_cnn_model.h5'))
except FileNotFoundError as e:
    print(f"Error: Model file not found - {e}")
    exit(1)

# Function to preprocess a single image
def preprocess_image(image_file):
    # Read image from file object
    img_array = np.frombuffer(image_file.read(), np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Image could not be loaded")
    
    # Resize and normalize (match training format: 128x128, grayscale)
    img = cv2.resize(img, (128, 128))
    img_normalized = img.astype('float32') / 255.0
    
    # For DT, RF, ANN: Flatten
    img_flat = img_normalized.flatten().reshape(1, -1)
    
    # For CNN: Keep 4D shape
    img_cnn = img_normalized.reshape(1, 128, 128, 1)
    
    return img_flat, img_cnn

# Predict with all pre-trained models
def predict_alzheimers(img_flat, img_cnn):
    # Decision Tree prediction
    dt_pred = dt_model.predict(img_flat)
    dt_label = class_names[dt_pred[0]]
    
    # Random Forest prediction
    rf_pred = rf_model.predict(img_flat)
    rf_label = class_names[rf_pred[0]]
    
    # ANN prediction
    ann_pred = ann_model.predict(img_flat, verbose=0)
    ann_label = class_names[np.argmax(ann_pred, axis=1)[0]]
    ann_probs = ann_pred[0]
    
    # CNN prediction
    cnn_pred = cnn_model.predict(img_cnn, verbose=0)
    cnn_label = class_names[np.argmax(cnn_pred, axis=1)[0]]
    cnn_probs = cnn_pred[0]
    
    return {
        'Decision Tree': dt_label,
        'Random Forest': rf_label,
        'ANN': {'label': ann_label, 'probabilities': ann_probs},
        'CNN': {'label': cnn_label, 'probabilities': cnn_probs}
    }

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        # Check if a file was uploaded
        if 'file' not in request.files:
            return render_template('upload.html', error='No file uploaded')
        file = request.files['file']
        if file.filename == '':
            return render_template('upload.html', error='No file selected')
        
        try:
            # Preprocess and predict using pre-trained models
            img_flat, img_cnn = preprocess_image(file)
            predictions = predict_alzheimers(img_flat, img_cnn)
            
            # Format probabilities for display
            predictions['ANN']['probabilities'] = [f"{p:.4f}" for p in predictions['ANN']['probabilities']]
            predictions['CNN']['probabilities'] = [f"{p:.4f}" for p in predictions['CNN']['probabilities']]
            
            return render_template('upload.html', predictions=predictions, class_names=class_names)
        except Exception as e:
            return render_template('upload.html', error=f"Error processing image: {str(e)}")
    
    return render_template('upload.html')

if __name__ == '__main__':
    app.run(debug=True)