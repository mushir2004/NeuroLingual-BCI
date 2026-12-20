import os
import mne

def download_physionet(subjects=range(1, 21), runs=[3, 4, 7, 8, 11, 12]):
    base_dir = "D:/BCI_Project_Data/PhysioNet"
    os.makedirs(base_dir, exist_ok=True)

    print(f"Downloading PhysioNet EEG data for {len(subjects)} subjects...")
    mne.set_config("MNE_DATASETS_EEGBCI_PATH", base_dir)

    paths = mne.datasets.eegbci.load_data(
        subjects=list(subjects),
        runs=runs,
        path=base_dir,
        update_path=False
    )

    print(f"Done. {len(paths)} EDF files ready in {base_dir}")

if __name__ == "__main__":
    download_physionet()