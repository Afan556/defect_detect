import cv2, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from utils import load_gt

root = Path("data/processed"); rows = []
for split in ["train", "val", "test"]:
    for img_p in (root / "images" / split).glob("*.jpg"):
        img = cv2.imread(str(img_p), 0); h, w = img.shape
        cls, box = load_gt(root / "labels" / split / f"{img_p.stem}.txt", w, h)
        for c, b in zip(cls, box):
            rows.append(dict(split=split, cls=c, area_frac=(b[2]-b[0])*(b[3]-b[1])/(w*h),
                             brightness=img.mean(), blur=cv2.Laplacian(img, cv2.CV_64F).var()))
df = pd.DataFrame(rows)
print(df.groupby(["split", "cls"]).size().unstack(fill_value=0))
print(df.groupby("cls")[["area_frac", "brightness", "blur"]].describe().T)

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
df.groupby("cls").size().plot.bar(ax=ax[0], title="Boxes per class")
ax[1].hist(df.area_frac, bins=40); ax[1].set_title("Box area / image area")
ax[2].hist(df.brightness, bins=40); ax[2].set_title("Image brightness")
plt.tight_layout(); plt.savefig("reports/eda.png", dpi=120)