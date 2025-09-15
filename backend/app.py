import torch
import torch.nn as nn
import numpy as np
import wfdb
import os
import tempfile
from flask import Flask, request, render_template, jsonify

# --- App Initialization ---
app = Flask(__name__)

# nginx fix
from werkzeug.middleware.proxy_fix import ProxyFix
app.wsgi_app = ProxyFix(app.wsgi_app)

# --- Model Definition ---
# The model architecture must be defined to load the state_dict
class Simple1DCNN(nn.Module):
    """A simple 1D CNN for ECG time-series classification."""
    def __init__(self, num_classes=2):
        super(Simple1DCNN, self).__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=7, stride=1, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=2)
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=2)
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1) # Global Average Pooling
        )
        self.fc_block = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.fc_block(x)
        return x

# --- Constants & Model Loading ---
MODEL_PATH = os.path.join('model', 'apnea_classifier_model.pth')
CLASS_NAMES = ['Нет апноэ', 'Апноэ'] # 0: No_Apnea, 1: Apnea
SAMPLES_PER_MINUTE = 6000 # 100Hz * 60 seconds

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

model = Simple1DCNN(num_classes=2)
try:
    # Load the trained weights
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval() # Set the model to evaluation mode
    print(f"Apnea model loaded successfully from {MODEL_PATH} on {device}.")
except FileNotFoundError:
    print(f"Error: Model file not found at {MODEL_PATH}")
    model = None
except Exception as e:
    print(f"An error occurred while loading the model: {e}")
    model = None


def process_signal_files(dat_file, hea_file):
    """
    Saves .dat and .hea files to a temporary directory, processes them
    with wfdb, and returns a tensor for the model.
    """
    # Basic validation
    if not dat_file or not hea_file:
        raise ValueError("Both .dat and .hea files must be provided.")
    
    dat_stem = os.path.splitext(dat_file.filename)[0]
    hea_stem = os.path.splitext(hea_file.filename)[0]
    if dat_stem != hea_stem:
        raise ValueError("The .dat and .hea files must have the same base name.")

    # Create a temporary directory to store both files
    with tempfile.TemporaryDirectory() as temp_dir:
        # Securely join path components
        dat_filename = os.path.basename(dat_file.filename)
        hea_filename = os.path.basename(hea_file.filename)
        dat_path = os.path.join(temp_dir, dat_filename)
        hea_path = os.path.join(temp_dir, hea_filename)
        
        dat_file.save(dat_path)
        hea_file.save(hea_path)
        
        # Read the signal data using the path stem
        record_path_stem = os.path.join(temp_dir, dat_stem)
        record = wfdb.rdrecord(record_path_stem)
        signal = record.p_signal[:, 0] # Use the first channel
        
        # Take the first minute of the signal
        segment = signal[:SAMPLES_PER_MINUTE]
        
        # If the signal is shorter than 1 minute, pad it with zeros
        if len(segment) < SAMPLES_PER_MINUTE:
            padding = np.zeros(SAMPLES_PER_MINUTE - len(segment))
            segment = np.concatenate([segment, padding])

        # Convert to tensor and add batch and channel dimensions (B, C, L)
        tensor = torch.from_numpy(segment).float().unsqueeze(0).unsqueeze(0)
        return tensor


# --- Routes ---
@app.route('/', methods=['GET'])
def index():
    """Renders the main page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Receives a signal file, predicts apnea, and returns the result."""
    if model is None:
        return jsonify({'error': 'Модель не загружена. Проверьте логи сервера.'}), 500

    if 'dat_file' not in request.files or 'hea_file' not in request.files:
        return jsonify({'error': 'Пожалуйста, загрузите оба файла: .dat и .hea'}), 400
    
    dat_file = request.files['dat_file']
    hea_file = request.files['hea_file']

    if dat_file.filename == '' or hea_file.filename == '':
        return jsonify({'error': 'Пожалуйста, выберите оба файла для загрузки.'}), 400

    try:
        tensor = process_signal_files(dat_file, hea_file)
        tensor = tensor.to(device)

        with torch.no_grad():
            outputs = model(tensor)
            _, predicted_idx = torch.max(outputs, 1)
            predicted_class = CLASS_NAMES[predicted_idx.item()]
        
        return jsonify({'prediction': predicted_class})
    
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': f'Во время прогнозирования произошла ошибка: {str(e)}'}), 500


if __name__ == '__main__':
    app.run()