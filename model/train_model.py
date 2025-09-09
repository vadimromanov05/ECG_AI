import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np

# --- Constants ---
IMAGE_WIDTH = 224
IMAGE_HEIGHT = 224
BATCH_SIZE = 32
EPOCHS = 15
DATA_DIR = 'data/ECG_DATA/train' # We will split this into train/validation
VALIDATION_SPLIT = 0.2

def create_model():
    """Builds the CNN model using a pre-trained ResNet18 and customizes the final layer."""
    # Using a pre-trained model is often more effective than starting from scratch
    model = models.resnet18(weights='IMAGENET1K_V1')
    
    # Freeze all the pre-trained layers
    for param in model.parameters():
        param.requires_grad = False
    
    # Replace the final fully connected layer
    # Parameters of newly constructed modules have requires_grad=True by default
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_ftrs, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, 5) # 5 categories now
    )
    
    return model

def plot_history(history):
    """Plots the training and validation accuracy and loss."""
    plt.figure(figsize=(12, 8))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['train_acc'], label='Training Accuracy')
    plt.plot(history['val_acc'], label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(history['train_loss'], label='Training Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    
    plt.savefig('training_history.png')
    plt.show()

def main():
    """Main function to run the training process."""
    # --- Check for GPU ---
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print("Training on the GPU: ", torch.cuda.get_device_name(0))
    else:
        print("Training on the CPU.")

    # --- Data Preprocessing and Augmentation ---
    # Normalization values for pre-trained models
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    
    # Transformations for the training data (with augmentation)
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    
    # Transformations for the validation data (only resize, crop, and normalize)
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])

    # --- Create Datasets and Dataloaders ---
    full_dataset = datasets.ImageFolder(DATA_DIR)
    
    # Split the dataset into training and validation sets
    num_train = len(full_dataset)
    split = int(np.floor(VALIDATION_SPLIT * num_train))
    val_size = split
    train_size = num_train - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # Apply the correct transforms to each split
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_transform

    dataloaders = {
        'train': DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4),
        'val': DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    }
    dataset_sizes = {'train': len(train_dataset), 'val': len(val_dataset)}
    class_names = full_dataset.classes
    print(f"Classes: {class_names}")

    # --- Build the Model ---
    model = create_model()
    model = model.to(device)

    # --- Loss Function and Optimizer ---
    criterion = nn.CrossEntropyLoss()
    # Only train the parameters of the final layer
    optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

    # --- Training Loop ---
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    for epoch in range(EPOCHS):
        print(f'Epoch {epoch+1}/{EPOCHS}')
        print('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'train':
                history['train_loss'].append(epoch_loss)
                history['train_acc'].append(epoch_acc.item())
            else:
                history['val_loss'].append(epoch_loss)
                history['val_acc'].append(epoch_acc.item())

    # --- Save the Model ---
    torch.save(model.state_dict(), 'ecg_classifier_model.pth')
    print("Model saved as ecg_classifier_model.pth")
    
    # --- Plot Training History ---
    plot_history(history)


if __name__ == '__main__':
    main() 