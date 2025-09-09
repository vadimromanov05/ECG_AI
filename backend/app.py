import torch
from torchvision import transforms
from PIL import Image
import io
import os
import sys
from flask import Flask, request, render_template, jsonify

# --- Add model directory to Python path ---
# This is to ensure we can import our model_utils
script_dir = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.join(os.path.dirname(script_dir), 'model')
sys.path.append(model_dir)

from model_utils import create_model, CLASS_NAMES

# --- Translation Dictionary ---
TRANSLATIONS = {
    'Abnormal_Heartbeat': 'Аномальный сердечный ритм',
    'Apnea': 'Апноэ',
    'History_of_MI': 'Инфаркт миокарда в анамнезе',
    'Myocardial_Infarction': 'Инфаркт миокарда',
    'Normal': 'Норма'
}

# --- App Initialization ---
app = Flask(__name__)

# nginx fix
from werkzeug.middleware.proxy_fix import ProxyFix
app.wsgi_app = ProxyFix(app.wsgi_app)

# --- Model Loading ---
MODEL_PATH = os.path.join(model_dir, 'ecg_classifier_model.pth')
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# We create the model architecture and then load the saved weights
model = create_model()
try:
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval() # Set the model to evaluation mode
    print(f"Model loaded successfully from {MODEL_PATH} on {device}.")
except FileNotFoundError:
    print(f"Error: Model file not found at {MODEL_PATH}")
    print("Please make sure the trained model exists.")
    model = None
except Exception as e:
    print(f"An error occurred while loading the model: {e}")
    model = None


def transform_image(image_bytes):
    """
    Takes image bytes, applies the necessary transformations, and returns a tensor.
    """
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    return transform(image).unsqueeze(0) # Add batch dimension

# --- Routes ---
@app.route('/', methods=['GET'])
def index():
    """Renders the main page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Receives an image, predicts its class, and returns the result."""
    if model is None:
        return jsonify({'error': 'Model is not loaded. Please check server logs.'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected for uploading'}), 400

    if file:
        try:
            image_bytes = file.read()
            tensor = transform_image(image_bytes)
            tensor = tensor.to(device)

            with torch.no_grad():
                outputs = model(tensor)
                _, predicted_idx = torch.max(outputs, 1)
                predicted_class_en = CLASS_NAMES[predicted_idx.item()]
                predicted_class_ru = TRANSLATIONS.get(predicted_class_en, predicted_class_en) # Fallback to English if no translation
            
            return jsonify({'prediction': predicted_class_ru})
        
        except Exception as e:
            return jsonify({'error': f'An error occurred during prediction: {str(e)}'}), 500

    return jsonify({'error': 'Unknown error occurred'}), 500


if __name__ == '__main__':
    app.run()