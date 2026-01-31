from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import joblib
import os

app = Flask(__name__)
CORS(app)

# Load model and label encoder
# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'skin_disease_transfer_learning_model.h5')
LABEL_ENCODER_PATH = os.path.join(BASE_DIR, 'Transfer_learning', 'transfer_label_encoder.pkl')

# Global variables for model and label encoder
model = None
label_encoder = None

def load_model():
    """Load the trained model and label encoder"""
    global model, label_encoder
    
    if model is None:
        print(f"Loading model from {MODEL_PATH}...")
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully!")
    
    if label_encoder is None:
        print(f"Loading label encoder from {LABEL_ENCODER_PATH}...")
        label_encoder = joblib.load(LABEL_ENCODER_PATH)
        print("Label encoder loaded successfully!")
        print(f"Classes: {label_encoder.classes_}")

# Load model on startup
load_model()

def preprocess_image(image_bytes):
    """Preprocess image for EfficientNetB0"""
    try:
        # Open image
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize to 224x224 (EfficientNetB0 input size)
        image = image.resize((224, 224))
        
        # Convert to array and ensure float32 type
        image_array = np.array(image, dtype=np.float32)
        
        # Apply EfficientNet preprocessing
        image_array = tf.keras.applications.efficientnet.preprocess_input(image_array)
        
        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)
        
        return image_array
    except Exception as e:
        print(f"Error preprocessing image: {str(e)}")
        raise

@app.route('/predict', methods=['POST'])
def predict():
    """Predict skin disease from uploaded image"""
    try:
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Read image bytes
        image_bytes = file.read()
        
        # Preprocess image
        processed_image = preprocess_image(image_bytes)
        
        # Make prediction
        predictions = model.predict(processed_image, verbose=0)
        probabilities = predictions[0]
        
        # Get class names
        class_names = label_encoder.classes_
        
        # Create results dictionary
        results = {}
        max_prob = 0
        max_class = None
        
        for i, class_name in enumerate(class_names):
            prob = float(probabilities[i])
            results[class_name] = prob
            if prob > max_prob:
                max_prob = prob
                max_class = class_name
        
        # Check if max probability is >= 70%
        if max_prob >= 0.70:
            # Map class names to frontend keys
            class_mapping = {
                'Basal_Cell_Carcinoma': 'bcc',
                'Eczema': 'eczema',
                'Melanocytic_Nevi': 'nevi',
                'Melanoma': 'melanoma',
                'Psoriasis': 'psoriasis'
            }
            
            disease_key = class_mapping.get(max_class, max_class.lower())
            confidence = round(max_prob * 100, 2)
            
            return jsonify({
                'diseaseKey': disease_key,
                'diseaseName': max_class.replace('_', ' '),
                'confidence': confidence,
                'probabilities': {k: round(v * 100, 2) for k, v in results.items()}
            })
        else:
            # Return "Normal" if no class has >= 70% probability
            return jsonify({
                'diseaseKey': 'normal',
                'diseaseName': 'Normal',
                'confidence': round(max_prob * 100, 2),
                'probabilities': {k: round(v * 100, 2) for k, v in results.items()},
                'message': 'No significant skin abnormalities detected. All predictions are below 70% confidence.'
            })
    
    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'label_encoder_loaded': label_encoder is not None
    })

if __name__ == '__main__':
    print("Starting Flask server...")
    print(f"Model path: {MODEL_PATH}")
    print(f"Label encoder path: {LABEL_ENCODER_PATH}")
    app.run(host='0.0.0.0', port=8000, debug=True)
