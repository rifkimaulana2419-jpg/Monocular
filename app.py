"""Dash: pose 2D dari webcam -> 3D. Taruh di folder pose3d_monocular, jalankan: python app.py"""
import sys
import threading
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import plotly.graph_objects as go
import torch
from dash import Patch, ctx, Dash, Input, Output, dcc, html
from flask import Response
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))
from model_hypr import load_lifting_net  # noqa: E402

IDX = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
KIRI = [(5, 7), (7, 9), (5, 11), (11, 13), (13, 15)]
KANAN = [(6, 8), (8, 10), (6, 12), (12, 14), (14, 16)]
TENGAH = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (11, 12)]


# ---------- Normalisasi: harus sama dengan saat training ----------
def _scale(p, per_axis):
    m = np.abs(p).max(axis=1 if per_axis else (1, 2), keepdims=True)
    return p / np.maximum(m, 1e-8)


def _bbox(p):
    return (p.max(1, keepdims=True) + p.min(1, keepdims=True)) / 2


CENTERS = {
    "pinggul": lambda p: p[:, [11, 12]].mean(1, keepdims=True),
    "rata-rata": lambda p: p.mean(1, keepdims=True),
    "kotak": _bbox,
    "hidung": lambda p: p[:, :1],
}


def cari_normalisasi():
    """Cocokkan beberapa cara normalisasi dengan data test.npz hasil training."""
    raw = np.load(ROOT / "data/raw/dataset_3d.npz")["pose_2d"].astype(np.float32)
    X = np.load(ROOT / "data/processed/test.npz")["X"][:5].reshape(5, -1)
    for nama, center in CENTERS.items():
        for per_axis in (False, True):
            f = lambda p, c=center, a=per_axis: _scale(p - c(p), a)
            semua = f(raw).reshape(len(raw), -1)
            if all(np.abs(semua - x).max(axis=1).min() < 1e-4 for x in X):
                print(f"Normalisasi cocok: pusat {nama}, skala per sumbu={per_axis}")
                return f
    raise SystemExit(
        "Normalisasi tidak cocok. Pastikan dataset_3d.npz sama dengan yang dipakai "
        "di 1_prepare_dataset.py, atau kirim isi skrip itu."
    )


normalisasi = cari_normalisasi()
model = load_lifting_net(str(ROOT / "models/best_model.pth"), torch.device("cpu"))

# 0 = webcam laptop, 1 = kamera lain, atau "http://ALAMAT-HP:8080/video"
KAMERA = 0

state = {"jpg": None, "pose": None, "info": "Membuka kamera...", "fps": 0.0}


class Halus:  # One Euro filter: stabil saat diam, responsif saat bergerak
    def __init__(self, cutoff, beta):
        self.c, self.b, self.x = cutoff, beta, None

    def reset(self):
        self.x = None

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        a = lambda c: 1 / (1 + 1 / (2 * np.pi * c * dt))
        self.dx = self.dx + a(1.0) * ((x - self.x) / dt - self.dx)
        self.x = self.x + a(self.c + self.b * np.abs(self.dx)) * (x - self.x)
        self.t = t
        return self.x.astype(np.float32)


def kamera():
    cap = cv2.VideoCapture(KAMERA)
    if not cap.isOpened():
        state["info"] = "Kamera gagal dibuka. Tutup aplikasi lain yang memakai kamera."
        return
    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_buffer=(ROOT / "models/pose_landmarker_lite.task").read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    f2, f3, last_ts = Halus(1.5, 5.0), Halus(1.0, 3.0), -1
    with vision.PoseLandmarker.create_from_options(opts) as det:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            ts = max(int(time.perf_counter() * 1000), last_ts + 1)
            if last_ts > 0:
                state["fps"] = 0.9 * state["fps"] + 100 / (ts - last_ts)
            last_ts = ts
            img = mp.Image(image_format=mp.ImageFormat.SRGB,
                           data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = det.detect_for_video(img, ts)
            if res.pose_landmarks:
                lm = res.pose_landmarks[0]
                p2 = np.array([[lm[i].x, lm[i].y] for i in IDX], dtype=np.float32)
                p2 = f2(p2, ts / 1000)
                x = torch.from_numpy(normalisasi(p2[None]).reshape(1, -1).astype(np.float32))
                with torch.no_grad():
                    p3 = model(x).numpy().reshape(17, 3)
                halus = f3(p3, ts / 1000)
                h, w = frame.shape[:2]
                for px, py in p2:
                    cv2.circle(frame, (int(px * w), int(py * h)), 5, (0, 220, 255), -1)
                utuh = all(lm[i].visibility > 0.5 for i in (27, 28))
                state["pose"] = halus
                state["info"] = "Seluruh badan terlihat." if utuh else \
                    "Kaki belum terlihat. Mundur agar hasil 3D lebih akurat."
            else:
                f2.reset()
                f3.reset()
                state["pose"] = None
                state["info"] = "Belum ada orang terdeteksi."
            state["jpg"] = cv2.imencode(".jpg", frame)[1].tobytes()


SUDUT = {"Depan": (0, -2.0, 0.25), "Serong": (1.3, -1.6, 0.6),
         "Samping": (2.0, 0, 0.25), "Atas": (0, -0.1, 2.3)}
SENDI = [("Siku kiri", 5, 7, 9), ("Siku kanan", 6, 8, 10),
         ("Lutut kiri", 11, 13, 15), ("Lutut kanan", 12, 14, 16)]


def figur(p, sudut="Serong"):
    fig = go.Figure()
    if p is not None:
        x, y, z = p[:, 0], p[:, 2], -p[:, 1]
        for tulang, warna in ((KIRI, "#4cc9f0"), (KANAN, "#ff7a59"), (TENGAH, "#eef2f8")):
            xs, ys, zs = [], [], []
            for a, b in tulang:
                xs += [x[a], x[b], None]
                ys += [y[a], y[b], None]
                zs += [z[a], z[b], None]
            fig.add_scatter3d(x=xs, y=ys, z=zs, mode="lines+markers", hoverinfo="skip",
                              line=dict(width=14, color=warna), marker=dict(size=5, color=warna))
    else:
        fig.add_scatter3d(x=[None], y=[None], z=[None])
    sumbu = dict(range=[-1, 1], showticklabels=False, title="", showbackground=False,
                 gridcolor="#2c364d", zeroline=False, showspikes=False)
    lantai = dict(sumbu, showbackground=True, backgroundcolor="#222b40")
    ex, ey, ez = SUDUT[sudut]
    fig.update_layout(
        showlegend=False, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
        uirevision=sudut,
        scene=dict(xaxis=sumbu, yaxis=sumbu, zaxis=lantai, aspectmode="cube",
                   camera=dict(eye=dict(x=ex * 0.8, y=ey * 0.8, z=ez * 0.8))))
    return fig


def derajat(p, a, b, c):
    u, v = p[a] - p[b], p[c] - p[b]
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-8)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def kartu_sudut(p):
    hasil = []
    for nama, a, b, c in SENDI:
        nilai = None if p is None else derajat(p, a, b, c)
        warna = "#4cc9f0" if "kiri" in nama else "#ff7a59"
        hasil.append(html.Div(className="sendi", children=[
            html.Span(nama),
            html.B("-" if nilai is None else f"{nilai:.0f}°"),
            html.Div(className="jalur", children=html.Div(style={
                "width": f"{(nilai or 0) / 1.8:.0f}%", "background": warna})),
        ]))
    return hasil


app = Dash(__name__, title="Studio Pose 3D")
app.index_string = """<!DOCTYPE html>
<html lang="id"><head>{%metas%}<title>{%title%}</title>{%favicon%}{%css%}
<link href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@75..125,400..800&display=swap" rel="stylesheet">
<style>
body{margin:0;background:#141a28;color:#eef2f8;font-family:Archivo,'Segoe UI',sans-serif}
main{max-width:1280px;margin:auto;padding:28px 24px}
header{display:flex;justify-content:space-between;align-items:end;gap:16px;flex-wrap:wrap}
h1{margin:0;font-size:38px;font-weight:800;font-stretch:120%}
h2{margin:0 0 12px;font-size:18px}
p{color:#a9b4cc;margin:6px 0}
.status{padding:10px 16px;border-left:4px solid #4cc9f0;background:#1e2638}
.panggung{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:20px;margin:22px 0}
.panel{background:#1b2233;border-radius:14px;padding:16px;min-width:0}
.panel img{width:100%;height:500px;object-fit:contain;background:#0e1320;border-radius:8px}
.seg{display:flex;gap:6px;flex-wrap:wrap}
.seg label{padding:6px 14px;border:1px solid #38445f;border-radius:20px;cursor:pointer}
.seg label:has(input:checked){background:#eef2f8;color:#141a28}
.seg input{position:absolute;opacity:0}
.seg label:focus-within{outline:2px solid #4cc9f0}
.baris{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:20px}
.sendi span{color:#a9b4cc}.sendi b{display:block;font-size:40px;font-stretch:80%}
.jalur{height:5px;background:#2c364d;border-radius:3px}.jalur div{height:100%;border-radius:3px}
table{width:100%;border-collapse:collapse;margin-top:8px}
th,td{text-align:left;padding:10px;border-bottom:1px solid #2c364d}
tr:last-child td{color:#4cc9f0;font-weight:700}
</style></head><body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>"""


@app.server.route("/video")
def video():
    def alir():
        while True:
            if state["jpg"]:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + state["jpg"] + b"\r\n"
            time.sleep(0.04)
    return Response(alir(), mimetype="multipart/x-mixed-replace; boundary=frame")


HASIL = [("Baseline MLP", "20,81", "15,37"), ("PyTorch", "16,47", "11,86")]
app.layout = html.Main([
    html.Header([
        html.Div([html.H1("Studio Pose 3D"),
                  html.P("Gerakan dari satu kamera, diangkat menjadi rangka 3D.")]),
        html.Div(id="info", className="status"),
    ]),
    html.Div(className="panggung", children=[
        html.Section(className="panel", children=[
            html.H2("Kamera"), html.Img(src="/video", alt="Video kamera"), html.P(id="fps")]),
        html.Section(className="panel", children=[
            dcc.RadioItems(id="sudut", options=list(SUDUT), value="Serong", className="seg"),
            dcc.Graph(id="pose3d", figure=figur(np.full((17, 3), np.nan)), style={"height": "490px"},
                      config={"displayModeBar": False}),
            html.P("Biru: kiri badan. Oranye: kanan. Seret untuk memutar.")]),
    ]),
    html.Section(className="panel", children=[
        html.H2("Sudut sendi saat ini"), html.Div(id="sendi", className="baris")]),
    html.Section(className="panel", style={"marginTop": "20px"}, children=[
        html.H2("Akurasi pada data test"),
        html.Table([
            html.Tr([html.Th(t) for t in ("Model", "MPJPE (mm)", "P-MPJPE (mm)")]),
            *[html.Tr([html.Td(v) for v in baris]) for baris in HASIL]]),
        html.P("Makin kecil makin baik. Label pembanding berasal dari MediaPipe, "
               "dengan data satu orang dalam satu sesi rekaman.")]),
    dcc.Interval(id="tik", interval=80),
])


@app.callback(Output("pose3d", "figure"), Input("tik", "n_intervals"), Input("sudut", "value"))
def gerak(n, sudut):
    p = state["pose"]
    fig = figur(np.full((17, 3), np.nan) if p is None else p, sudut)
    if not n or ctx.triggered_id == "sudut":
        return fig
    ubah = Patch()  # kirim titiknya saja, bukan seluruh grafik
    for i, garis in enumerate(fig.data):
        for k in "xyz":
            ubah["data"][i][k] = garis[k]
    return ubah


@app.callback(Output("info", "children"), Output("sendi", "children"),
              Output("fps", "children"), Input("tik", "n_intervals"))
def teks(_):
    return state["info"], kartu_sudut(state["pose"]), f"{state['fps']:.0f} frame per detik"


if __name__ == "__main__":
    threading.Thread(target=kamera, daemon=True).start()
    app.run(debug=False, port=8050)