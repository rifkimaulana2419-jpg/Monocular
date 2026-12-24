import argparse, os, joblib, numpy as np
from sklearn.neural_network import MLPRegressor

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", default="data/processed")
parser.add_argument("--out", default="models/baseline_mlp.joblib")
args = parser.parse_args()

tr = np.load(os.path.join(args.data_dir, "train.npz"))
va = np.load(os.path.join(args.data_dir, "val.npz"))

model = MLPRegressor(hidden_layer_sizes=(256, 128), max_iter=150, early_stopping=True, random_state=42)
model.fit(tr["X"], tr["Y"])
pred = model.predict(va["X"]).reshape(-1, 17, 3)
tgt = va["Y"].reshape(-1, 17, 3)
mpjpe_mm = np.linalg.norm(pred - tgt, axis=-1).mean() * 1000.0

os.makedirs(os.path.dirname(args.out), exist_ok=True)
joblib.dump(model, args.out)
print(f"[Baseline MLP] Val MPJPE: {mpjpe_mm:.2f} mm -> {args.out}")
