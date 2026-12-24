import argparse
import os
import numpy as np


def normalize_2d_pose(pose_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Normalisasi tiap frame 2D agar invarian terhadap posisi & skala di layar:
    1. Pusatkan ke titik tengah pinggul (index 11 & 12).
    2. Skala dengan jarak maksimum agar masuk rentang [-1, 1].
    """
    root = 0.5 * (pose_2d[:, 11:12, :] + pose_2d[:, 12:13, :])
    centered = pose_2d - root
    scale = np.max(np.abs(centered), axis=(1, 2), keepdims=True)
    scale = np.clip(scale, 1e-5, None)
    norm_2d = np.clip(centered / scale, -1.0, 1.0)
    return norm_2d.astype(np.float32), root.astype(np.float32), scale.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Preprocessing & split dataset 80/10/10")
    parser.add_argument("--input", type=str, default="data/raw/dataset_3d.npz")
    parser.add_argument("--out-dir", type=str, default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    data = np.load(args.input)
    pose_2d = data["pose_2d"].astype(np.float32)
    pose_3d = data["pose_3d"].astype(np.float32)

    # Filter frame yang mengandung NaN/Inf
    valid_mask = np.isfinite(pose_2d).all(axis=(1, 2)) & np.isfinite(pose_3d).all(axis=(1, 2))
    pose_2d = pose_2d[valid_mask]
    pose_3d = pose_3d[valid_mask]

    # Pastikan 3D tetap root-relative (dalam meter)
    root_3d = 0.5 * (pose_3d[:, 11:12, :] + pose_3d[:, 12:13, :])
    pose_3d = pose_3d - root_3d

    x_norm, _, _ = normalize_2d_pose(pose_2d)

    # Flatten fitur: (N, 34) dan (N, 51)
    n_samples = len(x_norm)
    X = x_norm.reshape(n_samples, -1)
    Y = pose_3d.reshape(n_samples, -1)

    rng = np.random.default_rng(args.seed)
    indices = rng.permutation(n_samples)

    n_train = int(0.8 * n_samples)
    n_val = int(0.1 * n_samples)

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    np.savez(os.path.join(args.out_dir, "train.npz"), X=X[train_idx], Y=Y[train_idx])
    np.savez(os.path.join(args.out_dir, "val.npz"), X=X[val_idx], Y=Y[val_idx])
    np.savez(os.path.join(args.out_dir, "test.npz"), X=X[test_idx], Y=Y[test_idx])

    print(f"Total valid samples: {n_samples}")
    print(f"Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")
    print(f"X range: [{X.min():.3f}, {X.max():.3f}] | Y shape: {Y.shape}")


if __name__ == "__main__":
    main()