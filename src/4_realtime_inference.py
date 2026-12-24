import argparse, math, os, time, urllib.request
import cv2
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from model_hypr import load_lifting_net

COCO_TO_MP_INDICES = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
EDGES = [(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"

class OneEuroFilter:
    def __init__(self, freq=30.0, min_cutoff=1.2, beta=0.05, d_cutoff=1.0):
        self.freq, self.min_cutoff, self.beta, self.d_cutoff = freq, min_cutoff, beta, d_cutoff
        self.x_prev = self.dx_prev = self.last_t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def __call__(self, x, t):
        dt = (1.0 / self.freq) if self.last_t is None else max(t - self.last_t, 1e-4)
        dx = np.zeros_like(x) if self.x_prev is None else (x - self.x_prev) / dt
        self.last_t = t
        a_d = self._alpha(self.d_cutoff, dt)
        edx = dx if self.dx_prev is None else a_d * dx + (1.0 - a_d) * self.dx_prev
        self.dx_prev = edx
        cutoff = self.min_cutoff + self.beta * np.abs(edx)
        a = np.clip(self._alpha(cutoff, dt), 0.0, 1.0)
        self.x_prev = x if self.x_prev is None else a * x + (1.0 - a) * self.x_prev
        return self.x_prev.copy()

def normalize_2d_single(pts):
    root = 0.5 * (pts[11:12] + pts[12:13])
    c = pts - root
    return np.clip(c / max(float(np.max(np.abs(c))), 1e-5), -1.0, 1.0).astype(np.float32)

def ensure_model(model_path: str):
    if not os.path.exists(model_path):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, model_path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="models/best_model.pth")
    parser.add_argument("--model", type=str, default="models/pose_landmarker_lite.task")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    ensure_model(args.model)
    model = load_lifting_net(args.checkpoint, torch.device("cpu"))
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Webcam tidak dapat dibuka.")

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=args.model),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    oef = OneEuroFilter()
    plt.ion()
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")
    start_t = time.perf_counter()
    prev_t = start_t

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.perf_counter()
            fps = 1.0 / max(now - prev_t, 1e-5)
            prev_t = now
            ts_ms = int((now - start_t) * 1000)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = landmarker.detect_for_video(mp_image, ts_ms)
            lat = 0.0
            if res.pose_landmarks:
                lm = res.pose_landmarks[0]
                pts = np.array([[lm[i].x, lm[i].y] for i in COCO_TO_MP_INDICES], dtype=np.float32)
                x = normalize_2d_single(pts).reshape(1, 34)
                t0 = time.perf_counter()
                with torch.no_grad():
                    pred = model(torch.from_numpy(x)).numpy().reshape(17, 3)
                lat = (time.perf_counter() - t0) * 1000.0
                s3 = oef(pred, now)

                h, w = frame.shape[:2]
                for px, py in pts:
                    cv2.circle(frame, (int(px * w), int(py * h)), 4, (0, 255, 255), -1)

                ax.cla()
                ax.scatter(s3[:,0], s3[:,2], -s3[:,1], c="tab:blue", s=24)
                for i, j in EDGES:
                    ax.plot([s3[i,0], s3[j,0]], [s3[i,2], s3[j,2]], [-s3[i,1], -s3[j,1]], c="tab:red", lw=2)
                ax.set_xlim(-0.8, 0.8); ax.set_ylim(-0.8, 0.8); ax.set_zlim(-0.9, 0.9)
                fig.canvas.draw_idle(); fig.canvas.flush_events()
            cv2.putText(frame, f"FPS: {fps:.1f} | Latency: {lat:.2f} ms", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
            cv2.imshow("Webcam 2D Pose", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release(); cv2.destroyAllWindows(); plt.close(fig)

if __name__ == "__main__":
    main()
