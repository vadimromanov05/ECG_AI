import torch.nn as nn
from torchvision import models

CLASS_NAMES = ['Abnormal_Heartbeat', 'Apnea', 'History_of_MI', 'Myocardial_Infarction', 'Normal']

def create_model():
    """Recreates the model architecture to load the state_dict."""
    model = models.resnet18(weights=None) # We don't need pre-trained weights, just the architecture
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_ftrs, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, len(CLASS_NAMES))
    )
    return model 