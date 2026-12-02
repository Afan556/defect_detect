import argparse, json
from pathlib import Path
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--data", default="data/processed/data.yaml")
ap.add_argument("--split", default="test"); ap.add_argument("--imgsz", type=int, default=640)
a = ap.parse_args()

m = YOLO(a.weights).val(data=a.data, split=a.split, imgsz=a.imgsz, conf=0.001, iou=0.6,
                        plots=True, project="reports/val", name=a.name, exist_ok=True)
names = m.names
res = {"map50_95": float(m.box.map), "map50": float(m.box.map50),
       "precision": float(m.box.mp), "recall": float(m.box.mr),
       "per_class_map50_95": {names[int(c)]: float(m.box.maps[int(c)]) for c in m.box.ap_class_index}}
Path("reports/metrics").mkdir(parents=True, exist_ok=True)
json.dump(res, open(f"reports/metrics/{a.name}.json", "w"), indent=2)
print(json.dumps(res, indent=2))