import argparse, cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True); ap.add_argument("--source", required=True)
ap.add_argument("--out", default="reports/demo.mp4"); ap.add_argument("--conf", type=float, default=0.25)
a = ap.parse_args()

model = YOLO(a.weights); cap = cv2.VideoCapture(a.source)
fps = cap.get(cv2.CAP_PROP_FPS) or 25; W = int(cap.get(3)); H = int(cap.get(4))
writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
while True:
    ok, frame = cap.read()
    if not ok: break
    writer.write(model.predict(frame, conf=a.conf, verbose=False)[0].plot())
cap.release(); writer.release(); print("Saved", a.out)