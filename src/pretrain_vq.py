import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from models.vq_encoder import EEGVQVAE

DATA_DIR = r"D:\NeuroLingual-BCI\data"
CKPT_DIR = r"D:\NeuroLingual-BCI\checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)

BATCH_SIZE = 32
EPOCHS = 25
LR = 3e-4


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    X_train = np.load(os.path.join(DATA_DIR, "physionet_train.npy"))
    X_val = np.load(os.path.join(DATA_DIR, "physionet_val.npy"))

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train)), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val)), batch_size=BATCH_SIZE, shuffle=False)

    model = EEGVQVAE(in_channels=64, latent_dim=512, codebook_size=2048).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == "cuda"))

    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss, train_perp = 0.0, 0.0

        for (x,) in train_loader:
            x = x.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
                recon, vq_loss, perp, _ = model(x)
                recon_loss = F.mse_loss(recon, x)
                loss = recon_loss + vq_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            train_perp += perp.item()

        model.eval()
        val_loss, val_perp = 0.0, 0.0
        with torch.no_grad():
            for (x,) in val_loader:
                x = x.to(device)
                with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
                    recon, vq_loss, perp, _ = model(x)
                    loss = F.mse_loss(recon, x) + vq_loss
                val_loss += loss.item()
                val_perp += perp.item()

        train_loss /= len(train_loader)
        train_perp /= len(train_loader)
        val_loss /= len(val_loader)
        val_perp /= len(val_loader)

        print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {train_loss:.4f} (Perp: {train_perp:.1f}) | Val Loss: {val_loss:.4f} (Perp: {val_perp:.1f})")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, "vq_physionet_best.pt"))

    print(f"\nPre-training complete. Best Val Loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()