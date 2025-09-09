import kaggle
import zipfile
import os

# The name of the dataset on Kaggle
dataset = 'evilspirit05/ecg-analysis'
# The path where we want to store our data
data_path = 'data'
zip_path = os.path.join(data_path, 'ecg-analysis.zip')

def download_and_unzip_dataset():
    """
    Downloads the ECG dataset from Kaggle and unzips it.
    """
    print(f"Downloading dataset '{dataset}'...")
    
    # Create the data directory if it doesn't exist
    os.makedirs(data_path, exist_ok=True)
    
    # Download the dataset
    kaggle.api.dataset_download_files(dataset, path=data_path, unzip=False)
    
    print("Download complete!")
    
    print(f"Unzipping '{zip_path}'...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(data_path)
    
    # Clean up the zip file
    os.remove(zip_path)
    
    print("Unzipping complete and zip file removed.")
    print(f"Dataset is ready in the '{data_path}' directory.")

if __name__ == '__main__':
    download_and_unzip_dataset() 