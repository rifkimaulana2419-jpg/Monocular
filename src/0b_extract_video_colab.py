import argparse, os, cv2, mediapipe as mp, numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="latihan.mp4")
    p.add_argument("--model", default="models/pose_landmarker_lite.task")
    p.add_argument("--output", default="data/raw/dataset_3d.npz")
    p.add_argument("--max-samples", type=int, default=3000)
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.output), exist_ok=True)
    opt = vision.PoseLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=a.model), running_mode=vision.RunningMode.VIDEO, num_poses=1)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    p2d, p3d, idx = [], [], 0
    with vision.PoseLandmarker.create_from_options(opt) as lm:
        while len(p2d) < a.max_samples:
            ok, frame = cap.read()
            if not ok: break
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), int((idx / fps) * 1000))
            idx += 1
            if res.pose_landmarks and res.pose_world_landmarks:
                a2, a3 = res.pose_landmarks[0], res.pose_world_landmarks[0]
                pts2 = np.array([[a2[i].x, a2[i].y] for i in COCO], dtype=np.float32)
                pts3 = np.array([[a3[i].x, a3[i].y, a3[i].z] for i in COCO], dtype=np.float32)
                p2d.append(pts2); p3d.append(pts3 - 0.5 * (pts3[11] + pts3[12]))
    cap.release()
    np.savez_compressed(a.output, pose_2d=np.stack(p2d), pose_3d=np.stack(p3d))
    print(f"Tersimpan {len(p2d)} sampel ke {a.output}")

if __name__ == "__main__":
    main()
