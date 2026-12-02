import argparse, json, shutil
from pathlib import Path
import cv2, numpy as np, yaml
from ultralytics import YOLO

def gaussian_blur(i): return cv2.GaussianBlur(i, (0, 0), 3)
def motion_blur(i, k=15):
    ker = np.zeros((k, k), np.float32); ker[k // 2, :] = 1 / k; return cv2.filter2D(i, -1, ker)
def dark(i): return cv2.convertScaleAbs(i, alpha=0.5, beta=-20)
def bright(i): return cv2.convertScaleAbs(i, alpha=1.4, beta=40)
def noise(i): return np.clip(i + np.random.default_rng(0).normal(0, 15, i.shape), 0, 255).astype(np.uint8)
def low_res(i):
    h, w = i.shape[:2]; return cv2.resize(cv2.resize(i, (w // 3, h // 3)), (w, h))
PERTURB = dict(clean=lambda i: i, gaussian_blur=gaussian_blur, motion_blur=motion_blur,
               dark=dark, bright=bright, noise=noise, low_res=low_res)

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--data", default="data/processed/data.yaml"); ap.add_argument("--imgsz", type=int, default=640)
a = ap.parse_args()

cfg = yaml.safe_load(open(a.data)); root = Path(a.data).parent
model = YOLO(a.weights); results = {}
for pname, fn in PERTURB.items():
    base = Path("data/stress") / pname
    (base / "images/test").mkdir(parents=True, exist_ok=True); (base / "labels/test").mkdir(parents=True, exist_ok=True)
    for p in (root / "images/test").glob("*.jpg"):
        cv2.imwrite(str(base / "images/test" / p.name), fn(cv2.imread(str(p))))
    for l in (root / "labels/test").glob("*.txt"): shutil.copy(l, base / "labels/test" / l.name)
    yaml.safe_dump({"path": str(base.resolve()), "train": "images/test", "val": "images/test", "names": cfg["names"]},
                   open(base / "data.yaml", "w"))
    m = model.val(data=str(base / "data.yaml"), imgsz=a.imgsz, plots=False, verbose=False)
    results[pname] = dict(map50_95=float(m.box.map), map50=float(m.box.map50))
    print(f"{pname:15s} mAP50-95 = {m.box.map:.3f}")
json.dump(results, open(f"reports/stress/{a.name}.json", "w"), indent=2)