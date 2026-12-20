import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """EMA Vector Quantizer with dead-code reset to prevent codebook collapse."""
    def __init__(self, num_embeddings=2048, embedding_dim=512, commitment_cost=0.25, decay=0.99, eps=1e-5):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.eps = eps

        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.normal_()
        self.embedding.weight.requires_grad = False  # Updated via EMA, not SGD

        self.register_buffer("ema_cluster_size", torch.zeros(num_embeddings))
        self.register_buffer("ema_w", self.embedding.weight.data.clone())

    def forward(self, z):
        # z: (B, T, D)
        flat_z = z.reshape(-1, self.embedding_dim).float()
        embed_w = self.embedding.weight.float()

        distances = (
            torch.sum(flat_z ** 2, dim=1, keepdim=True)
            + torch.sum(embed_w ** 2, dim=1)
            - 2 * torch.matmul(flat_z, embed_w.t())
        )

        encoding_indices = torch.argmin(distances, dim=1)
        encodings = F.one_hot(encoding_indices, self.num_embeddings).float()

        if self.training:
            # 1. EMA updates for cluster sizes and embedding sums
            cluster_size = encodings.sum(dim=0)
            self.ema_cluster_size.mul_(self.decay).add_(cluster_size, alpha=1 - self.decay)

            dw = torch.matmul(encodings.t(), flat_z)
            self.ema_w.mul_(self.decay).add_(dw, alpha=1 - self.decay)

            # Laplace smoothing
            n = self.ema_cluster_size.sum()
            smoothed_size = (self.ema_cluster_size + self.eps) / (n + self.num_embeddings * self.eps) * n
            self.embedding.weight.data.copy_(self.ema_w / smoothed_size.unsqueeze(1))

            # 2. Dead-code reset: reinitialize rarely used codes to random encoder outputs
            dead_mask = self.ema_cluster_size < 1.0
            if dead_mask.any():
                num_dead = dead_mask.sum().item()
                rand_idx = torch.randint(0, flat_z.shape[0], (num_dead,), device=flat_z.device)
                random_latents = flat_z[rand_idx]
                self.embedding.weight.data[dead_mask] = random_latents
                self.ema_w.data[dead_mask] = random_latents
                self.ema_cluster_size.data[dead_mask] = 1.0

        quantized = self.embedding(encoding_indices).view(z.shape)

        # Only commitment loss is needed when codebook uses EMA
        vq_loss = self.commitment_cost * F.mse_loss(quantized.detach(), z)
        quantized = z + (quantized - z).detach()

        avg_probs = encodings.mean(dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))

        return quantized, vq_loss, perplexity, encoding_indices.view(z.shape[0], z.shape[1])


class EEGVQVAE(nn.Module):
    """1D-CNN + Transformer Encoder -> Discrete Codex -> 1D-Transposed CNN Decoder."""
    def __init__(self, in_channels=64, latent_dim=512, codebook_size=2048):
        super().__init__()

        # Downsamples time axis by 16x: 800 -> 50 temporal tokens
        self.encoder_cnn = nn.Sequential(
            nn.Conv1d(in_channels, 128, kernel_size=7, stride=2, padding=3),  # 400
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Conv1d(128, 256, kernel_size=5, stride=2, padding=2),         # 200
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Conv1d(256, 512, kernel_size=5, stride=2, padding=2),         # 100
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Conv1d(512, latent_dim, kernel_size=3, stride=2, padding=1),  # 50
            nn.BatchNorm1d(latent_dim),
            nn.GELU(),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim, nhead=8, dim_feedforward=1024,
            dropout=0.1, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.vq = VectorQuantizer(num_embeddings=codebook_size, embedding_dim=latent_dim)

        # Reconstruction decoder (used for PhysioNet self-supervised pre-training)
        self.decoder_cnn = nn.Sequential(
            nn.ConvTranspose1d(latent_dim, 512, kernel_size=4, stride=2, padding=1),  # 100
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.ConvTranspose1d(512, 256, kernel_size=4, stride=2, padding=1),         # 200
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.ConvTranspose1d(256, 128, kernel_size=4, stride=2, padding=1),         # 400
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.ConvTranspose1d(128, in_channels, kernel_size=4, stride=2, padding=1), # 800
        )

    def encode(self, x):
        # x: (B, 64, 800)
        h = self.encoder_cnn(x)          # (B, 512, 50)
        h = h.transpose(1, 2)            # (B, 50, 512)
        h = self.transformer(h)          # (B, 50, 512)
        return self.vq(h)

    def forward(self, x):
        quantized, vq_loss, perplexity, indices = self.encode(x)
        recon = self.decoder_cnn(quantized.transpose(1, 2))  # (B, 64, 800)
        return recon, vq_loss, perplexity, indices