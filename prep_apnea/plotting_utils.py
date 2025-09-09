import wfdb
import numpy as np
import matplotlib.pyplot as plt
import os

# --- Shared Configuration ---
RAW_DATA_PATH = 'data/physionet_apnea_ecg/'
SAMPLES_PER_MINUTE = 100 * 60  # 100 Hz * 60 seconds

def process_segment(args):
    """
    Worker function to process a single one-minute segment.
    Plots the segment in a 4-row, multi-lead style to mimic the original dataset.
    """
    record_name, segment_idx, label, output_dir = args
    try:
        record_path = os.path.join(RAW_DATA_PATH, record_name)
        record = wfdb.rdrecord(record_path)
        signal = record.p_signal[:, 0]

        start_sample = segment_idx * SAMPLES_PER_MINUTE
        end_sample = (segment_idx + 1) * SAMPLES_PER_MINUTE
        
        # Ensure the segment is within the signal bounds
        if end_sample > len(signal):
            return f"Skipping {record_name}, minute {segment_idx+1}: segment out of bounds."

        segment = signal[start_sample:end_sample]
        
        # --- Create a 4x1 subplot to mimic the multi-lead ECG layout ---
        fig, axes = plt.subplots(4, 1, figsize=(10, 7))
        
        # Split the 60-second segment into four 15-second chunks
        chunks = np.array_split(segment, 4)
        
        # Determine the y-axis limits from the entire segment for consistency
        y_min = np.min(segment) - 0.5
        y_max = np.max(segment) + 0.5

        for i, ax in enumerate(axes):
            ax.plot(chunks[i], color='black', linewidth=0.6)
            
            # Style each subplot
            ax.set_ylim(y_min, y_max)
            ax.minorticks_on()
            ax.grid(which='major', linestyle='-', linewidth='0.5', color='red')
            ax.grid(which='minor', linestyle=':', linewidth='0.5', color='pink')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.set_facecolor('white')

        fig.patch.set_facecolor('white')
        plt.tight_layout(pad=0.5)
        
        image_name = f"{record_name}_minute_{segment_idx+1}.png"
        output_file_path = os.path.join(output_dir, image_name)
        plt.savefig(output_file_path, dpi=150)
        plt.close(fig)
        return None
    except Exception as e:
        return f"Error processing {record_name}, minute {segment_idx+1}: {e}" 