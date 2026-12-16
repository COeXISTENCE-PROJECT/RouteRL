"""
Fit PCA on scaled features (X_train.npy) and save:
  - trained_pca_model.pkl
  - pca_report.txt

Usage:
  python scripts/trainable_obs/train_pca.py --dir results
"""

import argparse
import os

import joblib
import numpy as np
from sklearn.decomposition import PCA

DEFAULT_RESULTS_DIR = "results"
K = 35
VARIANCE = 0.95


def main():
    parser = argparse.ArgumentParser(description="Fit PCA model for observation compression.")
    parser.add_argument("--dir", default=DEFAULT_RESULTS_DIR, help="Directory with X_train.npy / X_val.npy and outputs")
    args = parser.parse_args()

    X_train = np.load(os.path.join(args.dir, "X_train.npy"))
    X_val = np.load(os.path.join(args.dir, "X_val.npy"))
    print(f"Loaded datasets: train={X_train.shape}, val={X_val.shape}")

    pca = PCA().fit(X_train)

    cumulative = np.cumsum(pca.explained_variance_ratio_)
    variance_at_k = float(cumulative[min(K, len(cumulative)) - 1])
    k_for_target = int(np.searchsorted(cumulative, VARIANCE) + 1)

    # Evaluate reconstruction R2 using the first K components to match runtime truncation
    reduced_val = pca.transform(X_val)[:, :K]
    X_val_reconstructed = reduced_val @ pca.components_[:K] + pca.mean_
    val_r2 = 1.0 - ((X_val - X_val_reconstructed) ** 2).sum() / ((X_val - X_val.mean(0)) ** 2).sum()

    report = (
        "PCA Report\n"
        "==============================\n"
        f"input features:        {X_train.shape[1]}\n"
        f"total components:      {pca.n_components_}\n"
        f"variance @{K} comps:   {100 * variance_at_k:.2f}%\n"
        f"comps for {VARIANCE:.0%} var:   {k_for_target}\n"
        f"global R2 (val, top {K}): {val_r2:.4f}\n"
    )
    print(report)

    os.makedirs(args.dir, exist_ok=True)
    joblib.dump(pca, os.path.join(args.dir, "trained_pca_model.pkl"))
    with open(os.path.join(args.dir, "pca_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Saved outputs to {args.dir}: trained_pca_model.pkl, pca_report.txt")


if __name__ == "__main__":
    main()