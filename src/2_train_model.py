import argparse
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.neural_network import MLPRegressor
from torch.utils.data import DataLoader, TensorDataset


class Pose3DLiftingNet(nn.Module):
    def __init__(self, in_features: int = 34, out_features: int = 51, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.BatchNorm1d(1024),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def mpjpe_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean Per Joint Position Error (rata-rata jarak Euclidean 3D per sendi)."""
    pred_j = pred.view(-1, 17, 3)
    target_j = target.view(-1, 17, 3)
    dist = torch.linalg.norm(pred_j - target_j, dim=-1)
    return dist.mean()


def train_baseline(X_train, Y_train, X_val, Y_val, out_path):
    """Baseline MLPRegressor (juga bisa membandingkan prediksi Z/kedalaman)."""
    baseline = MLPRegressor(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        solver="adam",
        learning_rate_init=1e-3,
        max_iter=150,
        early_stopping=True,
        random_state=42,
    )
    baseline.fit(X_train, Y_train)
    val_pred = baseline.predict(X_val)

    val_mpjpe_mm = np.linalg.norm(
        (val_pred - Y_val).reshape(-1, 17, 3), axis=-1
    ).mean() * 1000.0
    val_z_mae_mm = np.abs(
        (val_pred - Y_val).reshape(-1, 17, 3)[:, :, 2]
    ).mean() * 1000.0

    joblib.dump(baseline, out_path)
    print(f"[Baseline MLP] Val MPJPE: {val_mpjpe_mm:.2f} mm | Val Z-MAE: {val_z_mae_mm:.2f} mm")


def main():
    parser = argparse.ArgumentParser(description="Train Baseline & PyTorch 3D Pose Model")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--models-dir", type=str, default="models")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha-mse", type=float, default=0.3, help="Bobot MSE dalam loss gabungan")
    args = parser.parse_args()

    os.makedirs(args.models_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")

    train_data = np.load(os.path.join(args.data_dir, "train.npz"))
    val_data = np.load(os.path.join(args.data_dir, "val.npz"))

    X_train, Y_train = train_data["X"], train_data["Y"]
    X_val, Y_val = val_data["X"], val_data["Y"]

    # 1. Baseline comparison
    train_baseline(
        X_train, Y_train, X_val, Y_val,
        os.path.join(args.models_dir, "baseline_mlp.joblib"),
    )

    # 2. PyTorch training
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(Y_train)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_x = torch.from_numpy(X_val).to(device)
    val_y = torch.from_numpy(Y_val).to(device)

    model = Pose3DLiftingNet(in_features=34, out_features=51, dropout=0.25).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8)
    mse_fn = nn.MSELoss()

    best_val_mpjpe = float("inf")
    best_path = os.path.join(args.models_dir, "best_model.pth")

    train_losses, val_losses, val_mpjpe_mm_hist = [], [], []

    for epoch in range(1, args.epochs + 1):
        model.train()
        batch_losses = []
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss_mpjpe = mpjpe_loss(pred, by)
            loss_mse = mse_fn(pred, by)
            loss = loss_mpjpe + args.alpha_mse * loss_mse
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        train_loss = float(np.mean(batch_losses))

        model.eval()
        with torch.no_grad():
            val_pred = model(val_x)
            v_mpjpe = mpjpe_loss(val_pred, val_y)
            v_mse = mse_fn(val_pred, val_y)
            val_loss = float((v_mpjpe + args.alpha_mse * v_mse).item())
            val_mpjpe_mm = float(v_mpjpe.item() * 1000.0)

        scheduler.step(val_loss)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_mpjpe_mm_hist.append(val_mpjpe_mm)

        if val_mpjpe_mm < best_val_mpjpe:
            best_val_mpjpe = val_mpjpe_mm
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "in_features": 34,
                    "out_features": 51,
                    "best_val_mpjpe_mm": best_val_mpjpe,
                },
                best_path,
            )

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val MPJPE: {val_mpjpe_mm:.2f} mm"
            )

    print(f"Model terbaik tersimpan di {best_path} (Best Val MPJPE: {best_val_mpjpe:.2f} mm)")

    # Plot grafik Loss & MPJPE
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(train_losses, label="Train Loss")
    ax1.plot(val_losses, label="Val Loss")
    ax1.set_title("Loss (MPJPE + MSE)")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(val_mpjpe_mm_hist, color="tab:orange", label="Val MPJPE (mm)")
    ax2.set_title("Validation MPJPE (mm)")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    curves_path = os.path.join(args.models_dir, "training_curves.png")
    plt.savefig(curves_path, dpi=150)
    print(f"Grafik tersimpan di {curves_path}")


if __name__ == "__main__":
    main()