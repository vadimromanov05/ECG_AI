import wfdb
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import random
from multiprocessing import Pool, cpu_count
from plotting_utils import process_segment, RAW_DATA_PATH, SAMPLES_PER_MINUTE

# --- Configuration ---
CORES = 14
OUTPUT_IMAGE_PATH = 'data/Apnea_ECG_Images/'

def create_balanced_images_parallel():
    """
    Scans data to find all apnea events, then creates a balanced dataset
    of Apnea vs. No_Appnea images using multiprocessing.
    """
    print("Scanning annotations to create a balanced dataset...")

    # --- Create output directories ---
    apnea_dir = os.path.join(OUTPUT_IMAGE_PATH, 'Apnea')
    no_apnea_dir = os.path.join(OUTPUT_IMAGE_PATH, 'No_Apnea')
    os.makedirs(apnea_dir, exist_ok=True)
    os.makedirs(no_apnea_dir, exist_ok=True)

    all_records = [f.split('.')[0] for f in os.listdir(RAW_DATA_PATH) if f.endswith('.apn')]
    # Filter for the 35 base training records only ('a'/'b'/'c' + 2 digits)
    # This avoids complex records like 'a01r' or test records like 'x01'
    record_files = [r for r in all_records if len(r) == 3 and r[0] in 'abc' and r[1:].isdigit()]
    record_files = sorted(list(set(record_files)))

    if not record_files:
        print(f"Error: No valid training records ('a', 'b', 'c' files with .apn) found in '{RAW_DATA_PATH}'.")
        return

    # --- Phase 1: Scan and collect all possible segments ---
    apnea_segments = []
    no_apnea_segments = []
    for record_name in tqdm(record_files, desc="Scanning records"):
        record_path = os.path.join(RAW_DATA_PATH, record_name)
        annotation = wfdb.rdann(record_path, 'apn')
        # Check that the signal file is long enough for all annotations
        record = wfdb.rdrecord(record_path)
        signal_minutes = len(record.p_signal) // SAMPLES_PER_MINUTE
        
        for i, label in enumerate(annotation.symbol):
            if i >= signal_minutes:
                continue # Annotation is out of bounds for the signal
            if label == 'A':
                apnea_segments.append((record_name, i, 'A', apnea_dir))
            elif label == 'N':
                no_apnea_segments.append((record_name, i, 'N', no_apnea_dir))

    # --- Phase 2: Balance the dataset ---
    num_apnea = len(apnea_segments)
    print(f"Found {num_apnea} minutes with apnea.")
    
    # Let's target a manageable number, e.g., 1000 of each, like you said.
    # This prevents creating a dataset that's too huge.
    TARGET_SIZE = 1000
    if num_apnea > TARGET_SIZE:
        print(f"Capping Apnea samples to {TARGET_SIZE} to keep dataset size manageable.")
        random.shuffle(apnea_segments)
        apnea_segments = apnea_segments[:TARGET_SIZE]

    num_apnea = len(apnea_segments) # Update count after capping
    print(f"Randomly selecting {num_apnea} minutes without apnea to create a balanced set.")
    
    random.shuffle(no_apnea_segments)
    balanced_no_apnea = no_apnea_segments[:num_apnea]

    tasks = apnea_segments + balanced_no_apnea
    random.shuffle(tasks)

    print(f"Total images to generate: {len(tasks)}")

    # --- Phase 3: Process in parallel ---
    with Pool(CORES) as pool:
        results = list(tqdm(pool.imap_unordered(process_segment, tasks), total=len(tasks), desc="Generating Images"))

    errors = [r for r in results if r is not None]
    if errors:
        print("\n--- Errors Occurred ---")
        for error in errors:
            print(error)
    
    print("\nImage conversion complete!")
    print(f"Images saved in '{OUTPUT_IMAGE_PATH}'")

if __name__ == '__main__':
    create_balanced_images_parallel() 