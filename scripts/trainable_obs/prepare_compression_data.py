"""
Prepare scaled train and validation datasets for PCA and Autoencoder training.

Takes a 2D NumPy array of raw observation vectors collected during a simulation
run with full SUMO edge observations (``trip_info_eta_sumo``, e.g., from an
``ippo_clusters`` run or any compatible experiment), shuffles and splits the
data into train and validation sets, fits a ``StandardScaler`` strictly on the
training split, and writes:
  - scaler.pkl    (fitted feature scaler used at runtime)
  - X_train.npy   (scaled training feature matrix)
  - X_val.npy     (scaled validation feature matrix)

Raw vectors can either be downloaded from Zenodo (if included in the release)
or collected from any experiment run configured with ``trip_info_eta_sumo``.

Usage:
  python scripts/trainable_obs/prepare_compression_data.py --data path/to/raw_observations.npy --dir results
"""

import argparse
import json
import os
from typing import Optional, Tuple

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

DEFAULT_RESULTS_DIR = "results"


def load_raw_observations(data_path: str) -> np.ndarray:
    """Load raw observation vectors as a 2D float32 array."""
    raw = np.load(data_path)
    if raw.ndim != 2:
        raise ValueError(f"Expected a 2D observation array, got shape {raw.shape}.")
    if raw.shape[0] < 2:
        raise ValueError(f"Expected at least 2 samples to split train/val, got {raw.shape[0]}.")
    return raw.astype(np.float32, copy=False)


def validate_sidecar_metadata(data_path: str, n_features: int) -> None:
    """Validate optional JSON metadata located next to the input array."""
    abs_data_path = os.path.abspath(data_path)
    stem, _ = os.path.splitext(abs_data_path)
    candidate_paths = [
        f"{stem}_meta.json",
        f"{stem}.meta.json",
    ]

    meta_path = next((p for p in candidate_paths if os.path.isfile(p)), None)
    if meta_path is None:
        return

    with open(meta_path, encoding="utf-8") as handle:
        metadata = json.load(handle)

    expected_len = metadata.get("edge_vec_len")
    if expected_len is not None and expected_len != n_features:
        raise ValueError(
            f"Metadata reports edge_vec_len={expected_len}, but array has {n_features} features."
        )

    obs_type = metadata.get("observation_type")
    if obs_type is not None and obs_type != "trip_info_eta_sumo":
        raise ValueError(
            f"Expected raw observations from 'trip_info_eta_sumo', got '{obs_type}'."
        )


def split_and_scale(
    features: np.ndarray,
    val_fraction: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Shuffle samples, split into train/val, and fit StandardScaler on train only."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be between 0 and 1 (exclusive), got {val_fraction}.")

    rng = np.random.default_rng(seed)
    shuffled = features[rng.permutation(features.shape[0])]

    n_val = max(1, min(shuffled.shape[0] - 1, int(shuffled.shape[0] * val_fraction)))
    val_raw = shuffled[:n_val]
    train_raw = shuffled[n_val:]

    scaler = StandardScaler().fit(train_raw)
    train_scaled = scaler.transform(train_raw).astype(np.float32)
    val_scaled = scaler.transform(val_raw).astype(np.float32)
    return train_scaled, val_scaled, scaler


def save_outputs(
    output_dir: str,
    scaler: StandardScaler,
    train_scaled: np.ndarray,
    val_scaled: np.ndarray,
) -> None:
    """Persist fitted scaler and scaled train/val arrays."""
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(scaler, os.path.join(output_dir, "scaler.pkl"))
    np.save(os.path.join(output_dir, "X_train.npy"), train_scaled)
    np.save(os.path.join(output_dir, "X_val.npy"), val_scaled)


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare scaled train and validation datasets for PCA and Autoencoder training."
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Path to a 2D .npy array of raw observation vectors collected from a run with trip_info_eta_sumo",
    )
    parser.add_argument(
        "--dir",
        default=DEFAULT_RESULTS_DIR,
        help="Output directory for scaler.pkl, X_train.npy, and X_val.npy",
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=0.1,
        help="Fraction of samples reserved for validation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling samples before splitting",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list] = None) -> None:
    args = parse_args(argv)

    raw_features = load_raw_observations(args.data)
    print(f"Loaded {raw_features.shape[0]} vectors with {raw_features.shape[1]} features.")

    validate_sidecar_metadata(args.data, raw_features.shape[1])

    train_scaled, val_scaled, scaler = split_and_scale(
        features=raw_features,
        val_fraction=args.val_frac,
        seed=args.seed,
    )
    print(f"Split complete: train={train_scaled.shape[0]}, val={val_scaled.shape[0]}.")

    save_outputs(
        output_dir=args.dir,
        scaler=scaler,
        train_scaled=train_scaled,
        val_scaled=val_scaled,
    )
    print(f"Saved scaler.pkl, X_train.npy, and X_val.npy to '{args.dir}'.")


if __name__ == "__main__":
    main()