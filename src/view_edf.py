import mne
import matplotlib.pyplot as plt

# The exact path to one of your downloaded PhysioNet run files
file_path = r"D:\BCI_Project_Data\PhysioNet\MNE-eegbci-data\files\eegmmidb\1.0.0\S001\S001R03.edfcd"

# Load the EDF file (preload=True loads the data into RAM)
raw = mne.io.read_raw_edf(file_path, preload=True)

# Print the metadata (number of channels, sampling frequency, etc.)
print("\n--- EEG Metadata ---")
print(raw.info)

# Plot an interactive graph showing 5 seconds of data across 20 channels
raw.plot(duration=5, n_channels=20, title="PhysioNet Subject 1 - Run 3")

# Keep the window open
plt.show(block=True)