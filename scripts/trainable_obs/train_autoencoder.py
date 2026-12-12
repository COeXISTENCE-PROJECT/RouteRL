"""
Train an Autoencoder on scaled features (X_train.npy) and save:
  - trained_encoder.pt  (encoder state_dict loaded by observation classes)
  - ae_report.txt       (training summary and validation metrics)

Usage:
  python scripts/trainable_obs/train_autoencoder.py --dir results
  python scripts/trainable_obs/train_autoencoder.py --dir results --epochs 3
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn

DEFAULT_RESULTS_DIR = "results"
LATENT_DIM = 35
EPOCHS = 100
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
PATIENCE = 10


def global_r2(X, X_hat):
    """Compute variance-weighted global R2 to avoid distortion from near-constant features."""
    return 1.0 - ((X - X_hat) ** 2).sum() / ((X - X.mean(0)) ** 2).sum()


class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        # Keep encoder layer indices aligned with runtime state_dict loading
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LeakyReLU(0.1),
            nn.Linear(512, 128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, 512),
            nn.LeakyReLU(0.1),
            nn.Linear(512, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def main():
    parser = argparse.ArgumentParser(description="Train Autoencoder for observation compression.")
    parser.add_argument("--dir", default=DEFAULT_RESULTS_DIR, help="Directory with X_train.npy / X_val.npy and outputs")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Maximum number of training epochs")
    args = parser.parse_args()

    X_train = np.load(os.path.join(args.dir, "X_train.npy"))
    X_val = np.load(os.path.join(args.dir, "X_val.npy"))
    print(f"Loaded datasets: train={X_train.shape}, val={X_val.shape}")

    np.random.seed(42)
    torch.manual_seed(42)

    model = Autoencoder(X_train.shape[1], LATENT_DIM)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()

    best_r2 = -np.inf
    best_epoch = 0
    best_encoder_state = None
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(X_train))
        for start in range(0, len(X_train), BATCH_SIZE):
            batch = torch.from_numpy(X_train[order[start:start + BATCH_SIZE]])
            loss = loss_fn(model(batch), batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            X_val_reconstructed = model(torch.from_numpy(X_val)).numpy()
        val_r2 = global_r2(X_val, X_val_reconstructed)
        print(f"epoch {epoch:3d}/{args.epochs} | val R2 = {val_r2:.4f}")

        if val_r2 > best_r2:
            best_r2 = val_r2
            best_epoch = epoch
            epochs_without_improvement = 0
            best_encoder_state = {k: v.clone() for k, v in model.encoder.state_dict().items()}
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print(f"Early stopping (no improvement for {PATIENCE} epochs)")
                break

    os.makedirs(args.dir, exist_ok=True)
    torch.save(best_encoder_state, os.path.join(args.dir, "trained_encoder.pt"))

    report = (
        "Autoencoder Report\n"
        "==============================\n"
        f"input features:        {X_train.shape[1]}\n"
        f"latent dimension:      {LATENT_DIM}\n"
        f"best epoch:            {best_epoch}\n"
        f"global R2 (val):       {best_r2:.4f}\n"
    )
    print(report)
    with open(os.path.join(args.dir, "ae_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Saved outputs to {args.dir}: trained_encoder.pt, ae_report.txt")


if __name__ == "__main__":
    main()