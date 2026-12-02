import argparse, yaml
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--epochs", type=int, default=None)   # override for smoke tests
a = ap.parse_args()

cfg = yaml.safe_load(open(a.config))
model = YOLO(cfg.pop("model"))
if a.epochs: cfg["epochs"] = a.epochs
model.train(project="runs", name=a.name, exist_ok=True, **cfg)
print("Weights:", model.trainer.save_dir / "weights" / "best.pt")