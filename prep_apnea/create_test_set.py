import os
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from plotting_utils import process_segment, RAW_DATA_PATH
import random

# --- Configuration ---
CORES = 14
OUTPUT_TEST_IMAGE_PATH = 'data/Apnea_ECG_Images_TEST/'
ANNOTATION_FILE = os.path.join(RAW_DATA_PATH, 'test-dataset-annos.txt')

def parse_test_annotations():
    """
    Parses the test-dataset-annos.txt file to get labels for the 'x' records.
    Handles the multi-line format of the annotation file.
    """
    annotations = {}
    current_record = None
    try:
        with open(ANNOTATION_FILE, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue

                # If the line doesn't start with a space/digit, it's a record name
                if not line[0].isspace() and not line[0].isdigit():
                    current_record = line.split()[0]
                    annotations[current_record] = []
                # Otherwise, it's an annotation line for the current record
                elif current_record:
                    # The annotations are the second part of the string, e.g., '0 NNNNAAA...'
                    labels_string = line.split()[1]
                    annotations[current_record].extend(list(labels_string))
    except FileNotFoundError:
        print(f"Error: Annotation file not found at {ANNOTATION_FILE}")
        return None
    except Exception as e:
        print(f"An error occurred parsing the annotation file: {e}")
        return None
        
    return annotations

def create_test_set_parallel():
    """
    Creates the test set images from the 'x' records using the official annotations.
    """
    print("Creating test set from 'x' records...")

    # --- Create output directories ---
    apnea_dir = os.path.join(OUTPUT_TEST_IMAGE_PATH, 'Apnea')
    no_apnea_dir = os.path.join(OUTPUT_TEST_IMAGE_PATH, 'No_Apnea')
    os.makedirs(apnea_dir, exist_ok=True)
    os.makedirs(no_apnea_dir, exist_ok=True)

    # --- Parse annotations and create tasks ---
    test_annotations = parse_test_annotations()
    if test_annotations is None:
        return # Stop if parsing failed

    tasks = []
    apnea_events = []
    no_apnea_events = []
    TARGET_SIZE_PER_CLASS = 250
    
    for record_name, labels in tqdm(test_annotations.items(), desc="Scanning test records"):
        for i, label in enumerate(labels):
            if label == 'A':
                apnea_events.append((record_name, i, 'A', apnea_dir))
            elif label == 'N':
                no_apnea_events.append((record_name, i, 'N', no_apnea_dir))
    
    print(f"Found {len(apnea_events)} Apnea events and {len(no_apnea_events)} No Apnea events in the test set.")
    
    # --- Balance and limit the test set ---
    random.shuffle(apnea_events)
    random.shuffle(no_apnea_events)
    
    apnea_events = apnea_events[:TARGET_SIZE_PER_CLASS]
    no_apnea_events = no_apnea_events[:TARGET_SIZE_PER_CLASS]

    tasks = apnea_events + no_apnea_events
    random.shuffle(tasks)

    print(f"Generating a balanced test set of {len(tasks)} images ({TARGET_SIZE_PER_CLASS} of each class).")

    # --- Process in parallel ---
    with Pool(CORES) as pool:
        results = list(tqdm(pool.imap_unordered(process_segment, tasks), total=len(tasks), desc="Generating Test Images"))

    errors = [r for r in results if r is not None]
    if errors:
        print("\n--- Errors Occurred ---")
        for error in errors:
            print(error)
    
    print("\nTest set image conversion complete!")
    print(f"Images saved in '{OUTPUT_TEST_IMAGE_PATH}'")

if __name__ == '__main__':
    create_test_set_parallel() 