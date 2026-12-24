import argparse, os, time, urllib.request
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

COCO_TO_MP_INDICES = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"

def ensure_model(model_path: str):
    if not os.path.exists(model_path):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, model_path)

def extract_coco17_from_tasks(landmarks_2d, landmarks_3d_world):
    pts_2d = np.array([[landmarks_2d[i].x, landmarks_2d[i].y] for i in COCO_TO_MP_INDICES], dtype=np.float32)
    pts_3d = np.array([[landmarks_3d_world[i].x, landmarks_3d_world[i].y, landmarks_3d_world[i].z] for i in COCO_TO_MP_INDICES], dtype=np.float32)
    root = 0.5 * (pts_3d[11] + pts_3d[12])
    return pts_2d, (pts_3d - root)

def draw_coco_points(frame, pts_2d):
    h, w = frame.shape[:2]
    for x, y in pts_2d:
        cv2.circle(frame, (int(x * w), int(y * h)), 4, (0, 255, 255), -1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="0")
    parser.add_argument("--output", type=str, default="data/raw/dataset_3d.npz")
    parser.add_argument("--model", type=str, default="models/pose_landmarker_lite.task")
    parser.add_argument("--max-samples", type=int, default=3000)
    parser.add_argument("--record-mode", action="store_true")
    args = parser.parse_args()

    ensure_model(args.model)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka sumber video: {args.source}")

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=args.model),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    pose_2d_list, pose_3d_list = [], []
    recording = args.record_mode
    start_t = time.perf_counter()

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while len(pose_2d_list) < args.max_samples:
            ok, frame = cap.read()
            if not ok:
                break
            ts_ms = int((time.perf_counter() - start_t) * 1000)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, ts_ms)

            if result.pose_landmarks and result.pose_world_landmarks:
                pts_2d, pts_3d = extract_coco17_from_tasks(result.pose_landmarks[0], result.pose_world_landmarks[0])
                if recording:
                    pose_2d_list.append(pts_2d)
                    pose_3d_list.append(pts_3d)
                draw_coco_points(frame, pts_2d)

            status = "RECORDING" if recording else "PAUSED"
            cv2.putText(frame, f"[{status}] {len(pose_2d_list)}/{args.max_samples}", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if recording else (0, 200, 255), 2)
            cv2.imshow("Collect 2D-3D Pose", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("r"):
                recording = not recording
                time.sleep(0.15)
            elif key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    if not pose_2d_list:
        raise RuntimeError("Tidak ada sampel yang terekam.")
    np.savez_compressed(args.output, pose_2d=np.stack(pose_2d_list), pose_3d=np.stack(pose_3d_list))
    print(f"Tersimpan {len(pose_2d_list)} sampel ke {args.output}")

if __name__ == "__main__":
    main()
