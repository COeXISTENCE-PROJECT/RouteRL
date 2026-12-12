# Dimensionality Reduction Observations (PCA & Autoencoder)

Pretrained weights for Ingolstadt (`trained_encoder.pt`, `trained_pca_model.pkl`, `scaler.pkl`)
are available on Zenodo: <https://doi.org/10.5281/zenodo.25132576>

## Generating Data and Training Models from Scratch

0. Collect raw observation vectors (`trip_info_eta_sumo`) from a run (e.g., `ippo_clusters` or any experiment configured with `trip_info_eta_sumo`) and save the 2D array as `.npy` (or download it from Zenodo if included in the record).
1. Prepare dataset and fit scaler:
   `python scripts/trainable_obs/prepare_compression_data.py --data path/to/raw_observations.npy --dir results`
2. Train autoencoder:
   `python scripts/trainable_obs/train_autoencoder.py --dir results`
3. Train PCA:
   `python scripts/trainable_obs/train_pca.py --dir results`
   