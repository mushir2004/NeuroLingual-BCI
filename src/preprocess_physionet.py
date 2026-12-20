import os
import glob
import numpy as np
import mne

# Suppress verbose MNE logs during batch processing
mne.set_log_level("WARNING")

RAW_DIR = r"D:\BCI_Project_Data\PhysioNet"
OUT_DIR = r"D:\NeuroLingual-BCI\data"
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_SFREQ = 160.0
WINDOW_SEC = 5.0  # 5s * 160Hz = 800 samples -> shape (64, 800)


def process_edf(file_path):
    raw = mne.io.read_raw_edf(file_path, preload=True)

    # Ensure consistent 160 Hz sampling rate across all files
    if raw.info["sfreq"] != TARGET_SFREQ:
        raw.resample(TARGET_SFREQ)

    # 0.5–30 Hz bandpass filter (standard cortical bands)
    raw.filter(l_freq=0.5, h_freq=30.0, fir_design="firwin")

    # Slice continuous recording into fixed 5-second windows
    epochs = mne.make_fixed_length_epochs(
        raw, duration=WINDOW_SEC, preload=True, proj=False
    )
    data = epochs.get_data()  # Shape: (n_windows, 64, 800)

    # Per-window, per-channel z-score normalization
    mean = data.mean(axis=-1, keepdims=True)
    std = data.std(axis=-1, keepdims=True) + 1e-8
    data = (data - mean) / std

    return data.astype(np.float32)


def main():
    edf_files = sorted(glob.glob(os.path.join(RAW_DIR, "**", "*.edf"), recursive=True))
    print(f"Found {len(edf_files)} EDF files. Processing...")

    train_chunks, val_chunks = [], []

    for idx, fpath in enumerate(edf_files, 1):
        # Extract subject ID from filename (e.g., S001R03.edf -> 1)
        fname = os.path.basename(fpath)
        subj_id = int(fname[1:4])

        windows = process_edf(fpath)

        # Subject-disjoint split: S001-S016 for train, S017-S020 for val
        if subj_id <= 16:
            train_chunks.append(windows)
        else:
            val_chunks.append(windows)

        if idx % 20 == 0 or idx == len(edf_files):
            print(f"Processed {idx}/{len(edf_files)} files")

    X_train = np.concatenate(train_chunks, axis=0)
    X_val = np.concatenate(val_chunks, axis=0)

    train_path = os.path.join(OUT_DIR, "physionet_train.npy")
    val_path = os.path.join(OUT_DIR, "physionet_val.npy")

    np.save(train_path, X_train)
    np.save(val_path, X_val)

    print(f"\nSaved train array: {X_train.shape} -> {train_path}")
    print(f"Saved val array:   {X_val.shape} -> {val_path}")


if __name__ == "__main__":
    main()