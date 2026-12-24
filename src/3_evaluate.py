import argparse
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch

from model_hypr import load_lifting_net

JOINT_NAMES = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_sho", "r_sho", "l_elb", "r_elb", "l_wri", "r_wri",
    "l_hip", "r_hip", "l_kne", "r_kne", "l_ank", "r_ank",
]


def compute_procrustes_aligned_mpjpe_mm(pred: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray]:
    """
    Menghitung P-MPJPE (rigid alignment: rotasi, translasi, skala) per frame.
    pred, target: (N, 17, 3) dalam meter.
    """
    aligned = np.zeros_like(pred)
    for i in range(len(pred)):
        p = pred[i]
        t = target[i]

        p_mean = p.mean(axis=0, keepdims=True)
        t_mean = t.mean(axis=0, keepdims=True)
        p0 = p - p_mean
        t0 = t - t_mean

        norm_p = np.linalg.norm(p0)
        norm_t = np.linalg.norm(t0)
        if norm_p < 1e-8 or norm_t < 1e-8:
            aligned[i] = p
            continue

        p0_s = p0 / norm_p
        t0_s = t0 / norm_t

        # Kabsch / SVD
        H = p0_s.T @ t0_s
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        scale = norm_t / norm_p
        aligned[i] = (scale * (p0 @ R.T)) + t_mean

    per_joint_err_mm = np.linalg.norm(aligned - target, axis=-1) * 1000.0
    return float(per_joint_err_mm.mean()), per_joint_err_mm.mean(axis=0)


def main():
    parser = argparse.ArgumentParser(description="Evaluasi MPJPE & P-MPJPE")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--checkpoint", type=str, default="models/best_model.pth")
    parser.add_argument("--baseline", type=str, default="models/baseline_mlp.joblib")
    parser.add_argument("--out-plot", type=str, default="models/eval_per_joint.png")
    args = parser.parse_args()

    test_data = np.load(os.path.join(args.data_dir, "test.npz"))
    X_test, Y_test = test_data["X"], test_data["Y"]
    target_3d = Y_test.reshape(-1, 17, 3)

    # Evaluasi Baseline
    if os.path.exists(args.baseline):
        baseline = joblib.load(args.baseline)
        base_pred = baseline.predict(X_test).reshape(-1, 17, 3)
        base_mpjpe = np.linalg.norm(base_pred - target_3d, axis=-1).mean() * 1000.0
        base_pmpjpe, _ = compute_procrustes_aligned_mpjpe_mm(base_pred, target_3d)
        print(f"[Baseline MLP] MPJPE: {base_mpjpe:.2f} mm | P-MPJPE: {base_pmpjpe:.2f} mm")

    # Evaluasi PyTorch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_lifting_net(args.checkpoint, device=device)
    model.eval()

    with torch.no_grad():
        pred_3d = model(torch.from_numpy(X_test).to(device)).cpu().numpy().reshape(-1, 17, 3)

    mpjpe_per_joint = np.linalg.norm(pred_3d - target_3d, axis=-1).mean(axis=0) * 1000.0
    mpjpe_mm = float(mpjpe_per_joint.mean())
    pmpjpe_mm, pmpjpe_per_joint = compute_procrustes_aligned_mpjpe_mm(pred_3d, target_3d)

    print(f"[PyTorch Best] MPJPE: {mpjpe_mm:.2f} mm | P-MPJPE: {pmpjpe_mm:.2f} mm")

    # Visualisasi error per sendi
    x_pos = np.arange(len(JOINT_NAMES))
    width = 0.38
    plt.figure(figsize=(12, 5))
    plt.bar(x_pos - width / 2, mpjpe_per_joint, width, label="MPJPE (mm)")
    plt.bar(x_pos + width / 2, pmpjpe_per_joint, width, label="P-MPJPE (mm)")
    plt.xticks(x_pos, JOINT_NAMES, rotation=35, ha="right")
    plt.ylabel("Error (mm)")
    plt.title("Error Estimasi 3D per Sendi (Test Set)")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.out_plot, dpi=150)
    print(f"Grafik error per sendi tersimpan di {args.out_plot}")


if __name__ == "__main__":
    main()
