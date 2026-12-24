# Estimasi Pose 3D dari Kamera Tunggal

Titik pose 2D dari MediaPipe diubah menjadi rangka 3D dengan PyTorch, ditampilkan lewat Dash.

## Cara menjalankan
    pip install -r requirements.txt
    python app.py

Buka http://127.0.0.1:8050

## Hasil (data test)
| Model | MPJPE (mm) | P-MPJPE (mm) |
|---|---|---|
| Baseline MLP | 20.81 | 15.37 |
| PyTorch | 16.47 | 11.86 |

Data berasal dari satu orang dalam satu sesi, dengan label 3D dari estimasi MediaPipe.
