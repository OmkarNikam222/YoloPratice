from pathlib import Path
from ultralytics import YOLO
import cv2
import time

# --- Paths ---
ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights" / "best_model.pt"   # matches your tree

# --- Load YOLOv8 model ---
print(f"Loading: {WEIGHTS}")
model = YOLO(str(WEIGHTS))   # <-- this defines `model`

# --- Video capture ---
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # CAP_DSHOW helps on Windows webcams
if not cap.isOpened():
    raise RuntimeError("Could not open camera. Try a different index like 1, or a video file path.")

prev_t = time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # Inference
    results = model(frame)       # or model.predict(frame, conf=0.25)

    # Annotated frame
    annotated = results[0].plot()

    # (optional) FPS overlay
    now = time.time()
    fps = 1.0 / (now - prev_t) if now > prev_t else 0.0
    prev_t = now
    cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("YOLOv8 + OpenCV", annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
