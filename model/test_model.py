import torch
from torchvision import models, transforms
from PIL import Image
import argparse
import os
from model_utils import create_model, CLASS_NAMES

# --- Constants ---
MODEL_PATH = 'model/ecg_classifier_model.pth'


def predict(image_path, model, device):
    """
    Loads an image, preprocesses it, and predicts the class using the trained model.
    """
    # --- Image Preprocessing ---
    # Must be the same transformations as the validation set in train_model.py
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])

    # --- Prediction ---
    try:
        image = Image.open(image_path).convert('RGB')
    except FileNotFoundError:
        return f"Error: The file '{image_path}' was not found."
        
    image_tensor = transform(image).unsqueeze(0) # Add batch dimension
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted_idx = torch.max(outputs, 1)
        predicted_class = CLASS_NAMES[predicted_idx.item()]

    return f"The model predicts this ECG is: {predicted_class}"


def main():
    """Main function to load the model and run prediction."""
    # --- Argument Parser ---
    parser = argparse.ArgumentParser(description='Test the ECG classifier with a single image.')
    parser.add_argument('image_path', type=str, help='The path to the ECG image you want to test.')
    args = parser.parse_args()
    
    # --- Device Configuration ---
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # --- Load Model ---
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found at '{MODEL_PATH}'")
        print("Please make sure you've trained the model and placed 'ecg_classifier_model.pth' in the 'model' directory.")
        return
        
    model = create_model()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval() # Set the model to evaluation mode

    # --- Get Prediction ---
    result = predict(args.image_path, model, device)
    print(result)


if __name__ == '__main__':
    main() 