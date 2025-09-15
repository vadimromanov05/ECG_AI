import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import os
from glob import glob
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# --- Configuration ---
DATA_DIR = 'data/Apnea_ECG_Signals/'
EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 0.001
MODEL_SAVE_PATH = 'model/apnea_classifier_model.pth'
HISTORY_PLOT_PATH = 'apnea_training_history.png'

class SignalDataset(Dataset):
    """Custom PyTorch Dataset for loading ECG signal .npy files."""
    def __init__(self, file_paths, labels):
        self.file_paths = file_paths
        self.labels = labels

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        # Load the numpy file
        signal = np.load(self.file_paths[idx])
        # Add a channel dimension (C, L) -> (1, 6000)
        signal = torch.from_numpy(signal).float().unsqueeze(0)
        label = self.labels[idx]
        return signal, label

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

def plot_history(history):
    """Plots and saves the training and validation accuracy and loss."""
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
    
    plt.savefig(HISTORY_PLOT_PATH)
    print(f"Training history plot saved to '{HISTORY_PLOT_PATH}'")
    plt.show()

def main():
    """Main function to run the training process."""
    # --- Check for GPU ---
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print(f"Training on the GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Training on the CPU.")

    # --- Load File Paths and Create Datasets ---
    apnea_files = glob(os.path.join(DATA_DIR, '**', 'Apnea', '*.npy'), recursive=True)
    no_apnea_files = glob(os.path.join(DATA_DIR, '**', 'No_Apnea', '*.npy'), recursive=True)

    # Create labels: 0 for No_Apnea, 1 for Apnea
    apnea_labels = [1] * len(apnea_files)
    no_apnea_labels = [0] * len(no_apnea_files)

    all_files = no_apnea_files + apnea_files
    all_labels = no_apnea_labels + apnea_labels

    # Split into training and validation sets
    train_files, val_files, train_labels, val_labels = train_test_split(
        all_files, all_labels, test_size=0.2, random_state=42, stratify=all_labels
    )
    
    train_dataset = SignalDataset(train_files, train_labels)
    val_dataset = SignalDataset(val_files, val_labels)

    dataloaders = {
        'train': DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True),
        'val': DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    }
    dataset_sizes = {'train': len(train_dataset), 'val': len(val_dataset)}
    print(f"Training on {dataset_sizes['train']} samples, validating on {dataset_sizes['val']} samples.")

    # --- Build the Model ---
    model = Simple1DCNN(num_classes=2).to(device)
    
    # --- Loss Function and Optimizer ---
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- Training Loop ---
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_acc = 0.0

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
            
            # Store history
            history[f'{phase}_loss'].append(epoch_loss)
            history[f'{phase}_acc'].append(epoch_acc.item())
            
            # Save the best model
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                torch.save(model.state_dict(), MODEL_SAVE_PATH)
                print(f"New best model saved with accuracy: {best_acc:.4f}")

    print("\nTraining complete!")
    print(f"Best validation Accuracy: {best_acc:.4f}")
    
    plot_history(history)


if __name__ == '__main__':
    main() 