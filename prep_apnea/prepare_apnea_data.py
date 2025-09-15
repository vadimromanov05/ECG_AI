import wfdb
import numpy as np
import os
from tqdm import tqdm
import random
from multiprocessing import Pool, cpu_count
import shutil

# --- Configuration ---
RAW_DATA_PATH = 'data/physionet_apnea_ecg/'
OUTPUT_SIGNAL_PATH = 'data/Apnea_ECG_Signals/'
SAMPLES_PER_MINUTE = 100 * 60  # 100 Hz * 60 seconds
TARGET_SAMPLES_PER_CLASS = 4000 # How many samples for Apnea and No_Apnea
TEST_SET_RATIO = 0.2 # 20% of the data will be for testing
CORES_TO_USE = cpu_count() - 1 if cpu_count() > 1 else 1

def process_and_save_segment(args):
    """
    Worker function to process a single one-minute segment and save it as a .npy file.
    """
    record_name, segment_idx, label, output_dir = args
    try:
        record_path = os.path.join(RAW_DATA_PATH, record_name)
        record = wfdb.rdrecord(record_path)
        signal = record.p_signal[:, 0]

        start_sample = segment_idx * SAMPLES_PER_MINUTE
        end_sample = (segment_idx + 1) * SAMPLES_PER_MINUTE
        
        if end_sample > len(signal):
            return f"Skipping {record_name}, minute {segment_idx+1}: segment out of bounds."

        segment = signal[start_sample:end_sample]
        
        # Save the segment as a numpy file
        file_name = f"{record_name}_minute_{segment_idx+1}.npy"
        output_file_path = os.path.join(output_dir, file_name)
        np.save(output_file_path, segment)
        
        return None
    except Exception as e:
        return f"Error processing {record_name}, minute {segment_idx+1}: {e}"

def create_balanced_dataset():
    """
    Scans annotations to find all apnea events, then creates a balanced, split
    dataset of Apnea vs. No_Apnea signals.
    """
    print("Scanning annotations to create a balanced time-series dataset...")

    # --- Clean and Create output directories ---
    if os.path.exists(OUTPUT_SIGNAL_PATH):
        print(f"Removing existing directory: {OUTPUT_SIGNAL_PATH}")
        shutil.rmtree(OUTPUT_SIGNAL_PATH)
    
    train_apnea_dir = os.path.join(OUTPUT_SIGNAL_PATH, 'train', 'Apnea')
    train_no_apnea_dir = os.path.join(OUTPUT_SIGNAL_PATH, 'train', 'No_Apnea')
    test_apnea_dir = os.path.join(OUTPUT_SIGNAL_PATH, 'test', 'Apnea')
    test_no_apnea_dir = os.path.join(OUTPUT_SIGNAL_PATH, 'test', 'No_Apnea')
    
    os.makedirs(train_apnea_dir, exist_ok=True)
    os.makedirs(train_no_apnea_dir, exist_ok=True)
    os.makedirs(test_apnea_dir, exist_ok=True)
    os.makedirs(test_no_apnea_dir, exist_ok=True)

    all_records = [f.split('.')[0] for f in os.listdir(RAW_DATA_PATH) if f.endswith('.apn')]
    record_files = sorted(list(set(r for r in all_records if len(r) == 3 and r[0] in 'abc' and r[1:].isdigit())))

    if not record_files:
        print(f"Error: No valid training records found in '{RAW_DATA_PATH}'.")
        return

    # --- Phase 1: Scan and collect all possible segments ---
    apnea_segments = []
    no_apnea_segments = []
    for record_name in tqdm(record_files, desc="Scanning records"):
        record_path = os.path.join(RAW_DATA_PATH, record_name)
        try:
            annotation = wfdb.rdann(record_path, 'apn')
            record = wfdb.rdrecord(record_path)
            signal_minutes = len(record.p_signal) // SAMPLES_PER_MINUTE
            
            for i, label in enumerate(annotation.symbol):
                if i < signal_minutes: # Ensure annotation is within signal bounds
                    if label == 'A':
                        apnea_segments.append((record_name, i, 'A'))
                    elif label == 'N':
                        no_apnea_segments.append((record_name, i, 'N'))
        except Exception as e:
            print(f"Could not process record {record_name}: {e}")

    # --- Phase 2: Balance and Split the dataset ---
    random.shuffle(apnea_segments)
    random.shuffle(no_apnea_segments)

    # Cap the number of samples to the target size or the available size
    num_apnea = min(len(apnea_segments), TARGET_SAMPLES_PER_CLASS)
    num_no_apnea = min(len(no_apnea_segments), num_apnea) # Balance against the (potentially capped) apnea class

    apnea_segments = apnea_segments[:num_no_apnea]
    no_apnea_segments = no_apnea_segments[:num_no_apnea]
    
    print(f"Found {len(apnea_segments)} Apnea and {len(no_apnea_segments)} No-Apnea samples.")

    # Split into train and test sets
    apnea_test_size = int(len(apnea_segments) * TEST_SET_RATIO)
    no_apnea_test_size = int(len(no_apnea_segments) * TEST_SET_RATIO)

    test_apnea = apnea_segments[:apnea_test_size]
    train_apnea = apnea_segments[apnea_test_size:]
    
    test_no_apnea = no_apnea_segments[:no_apnea_test_size]
    train_no_apnea = no_apnea_segments[no_apnea_test_size:]

    # Prepare tasks for parallel processing
    tasks = []
    tasks.extend([(r, s, l, train_apnea_dir) for r, s, l in train_apnea])
    tasks.extend([(r, s, l, train_no_apnea_dir) for r, s, l in train_no_apnea])
    tasks.extend([(r, s, l, test_apnea_dir) for r, s, l in test_apnea])
    tasks.extend([(r, s, l, test_no_apnea_dir) for r, s, l in test_no_apnea])
    
    print(f"Total signals to generate: {len(tasks)}")
    print(f"Using {CORES_TO_USE} cores for processing.")

    # --- Phase 3: Process in parallel ---
    with Pool(CORES_TO_USE) as pool:
        results = list(tqdm(pool.imap_unordered(process_and_save_segment, tasks), total=len(tasks), desc="Generating Signals"))

    errors = [r for r in results if r is not None]
    if errors:
        print("\n--- Errors Occurred ---")
        for error in errors:
            print(error)
    
    print("\nSignal data preparation complete!")
    print(f"Train/Test data saved in '{OUTPUT_SIGNAL_PATH}'")

if __name__ == '__main__':
    create_balanced_dataset() 