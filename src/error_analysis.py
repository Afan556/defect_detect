import argparse
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np, pandas as pd, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from ultralytics import YOLO
from utils import iou_matrix, load_gt

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--data", default="data/processed/data.yaml")
ap.add_argument("--split", default="test"); ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--imgsz", type=int, default=640); ap.add_argument("--gallery_n", type=int, default=12)
a = ap.parse_args()

IOU_T = 0.5
cfg = yaml.safe_load(open(a.data)); names = cfg["names"]; root = Path(a.data).parent
out = Path("reports/error_analysis") / a.name; out.mkdir(parents=True, exist_ok=True)
paths = sorted(str(p) for p in (root / "images" / a.split).glob("*.jpg"))

gt_rows, pred_rows, per_image = [], [], {}
for res in YOLO(a.weights).predict(paths, conf=a.conf, imgsz=a.imgsz, stream=True, verbose=False):
    img = res.orig_img; h, w = img.shape[:2]; gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur, bright, contrast = cv2.Laplacian(gray, cv2.CV_64F).var(), gray.mean(), gray.std()
    stem = Path(res.path).stem
    gcls, gbox = load_gt(root / "labels" / a.split / f"{stem}.txt", w, h)
    pbox = res.boxes.xyxy.cpu().numpy(); pconf = res.boxes.conf.cpu().numpy()
    pcls = res.boxes.cls.cpu().numpy().astype(int)
    iou = iou_matrix(pbox, gbox)

    gi = iou_matrix(gbox, gbox); np.fill_diagonal(gi, 0)
    g_overlap = gi.max(1) if len(gbox) > 1 else np.zeros(len(gbox))
    g_area = (gbox[:, 2]-gbox[:, 0]) * (gbox[:, 3]-gbox[:, 1]) / (w*h) if len(gbox) else []

    matched = set(); p_status = ["?"] * len(pbox); g_status = ["FN"] * len(gbox)
    for i in np.argsort(-pconf):                       # greedy match, highest confidence first
        cand = [j for j in range(len(gbox)) if gcls[j] == pcls[i] and j not in matched and iou[i, j] >= IOU_T]
        if cand:
            j = max(cand, key=lambda j: iou[i, j]); matched.add(j); p_status[i] = "TP"; g_status[j] = "TP"; continue
        true_cls = None
        if len(gbox) == 0: p_status[i] = "background"
        else:
            j = int(iou[i].argmax()); best = iou[i, j]
            if best >= IOU_T and gcls[j] == pcls[i]: p_status[i] = "duplicate"
            elif best >= IOU_T: p_status[i] = "class_confusion"; true_cls = int(gcls[j])
            elif best >= 0.1 and gcls[j] == pcls[i]: p_status[i] = "localization"
            else: p_status[i] = "background"
        pred_rows.append(dict(image=stem, cls=int(pcls[i]), conf=float(pconf[i]), status=p_status[i], true_cls=true_cls))
    for i in range(len(pbox)):
        if p_status[i] == "TP": pred_rows.append(dict(image=stem, cls=int(pcls[i]), conf=float(pconf[i]), status="TP", true_cls=int(pcls[i])))

    fn_reason = {}
    for j in range(len(gbox)):
        if g_status[j] == "TP": continue
        col = iou[:, j] if len(pbox) else np.zeros(0)
        fn_reason[j] = ("misclassified" if (col >= IOU_T).any() else
                        "poor_localization" if (col >= 0.1).any() else "missed_entirely")
    for j in range(len(gbox)):
        gt_rows.append(dict(image=stem, cls=int(gcls[j]), hit=g_status[j] == "TP", fn_reason=fn_reason.get(j),
                            area_frac=float(g_area[j]), overlap=float(g_overlap[j]),
                            blur=blur, brightness=bright, contrast=contrast))
    per_image[stem] = dict(path=res.path, gbox=gbox, gcls=gcls, g_status=g_status, g_reason=fn_reason,
                           pbox=pbox, pcls=pcls, pconf=pconf, p_status=p_status)

G, P = pd.DataFrame(gt_rows), pd.DataFrame(pred_rows)
G.to_csv(out / "gt_table.csv", index=False); P.to_csv(out / "pred_table.csv", index=False)

# ---- 1. Error-type breakdown
fp = P[P.status != "TP"].status.value_counts(); fn = G[~G.hit].fn_reason.value_counts()
print("\nFalse positive types:\n", fp, "\n\nFalse negative types:\n", fn)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
fp.plot.bar(ax=ax[0], title="False positives by type"); fn.plot.bar(ax=ax[1], title="False negatives by type")
plt.tight_layout(); plt.savefig(out / "error_types.png", dpi=120); plt.close()

# ---- 2. Recall sliced by attribute (the "where does it fail?" table)
def sliced(df, col, labels=("low", "mid", "high")):
    d = df.copy(); d["slice"] = pd.qcut(d[col], 3, labels=labels, duplicates="drop")
    return d.groupby("slice", observed=True).agg(n=("hit", "size"), recall=("hit", "mean"))
G["overlap_group"] = np.where(G.overlap > 0.1, "overlapping", "isolated")
tables = {"object_size": sliced(G, "area_frac"), "image_blur(low=blurry)": sliced(G, "blur"),
          "brightness": sliced(G, "brightness"), "contrast": sliced(G, "contrast"),
          "overlap": G.groupby("overlap_group").agg(n=("hit", "size"), recall=("hit", "mean")),
          "class": G.assign(cls=G.cls.map(names)).groupby("cls").agg(n=("hit", "size"), recall=("hit", "mean"))}
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, (k, t) in zip(axes.ravel(), tables.items()):
    print(f"\nRecall by {k}\n{t.round(3)}"); t.recall.plot.bar(ax=ax, title=f"Recall by {k}", ylim=(0, 1))
    t.to_csv(out / f"recall_by_{k.split('(')[0]}.csv")
plt.tight_layout(); plt.savefig(out / "recall_slices.png", dpi=120); plt.close()

# ---- 3. Class confusion pairs
cc = P[P.status == "class_confusion"]
if len(cc):
    pairs = cc.assign(true=cc.true_cls.map(names), pred=cc.cls.map(names)).groupby(["true", "pred"]).size().sort_values(ascending=False)
    print("\nTop confusions (true -> predicted):\n", pairs.head(10)); pairs.to_csv(out / "confusions.csv")

# ---- 4. Failure galleries (visual evidence for your write-up)
def draw(stem, d):
    img = cv2.imread(d["path"]); 
    for b, s, j in zip(d["gbox"], d["g_status"], range(len(d["gbox"]))):
        color = (0, 200, 0) if s == "TP" else (0, 220, 255)         # green = found GT, yellow = MISSED GT
        cv2.rectangle(img, tuple(b[:2].astype(int)), tuple(b[2:].astype(int)), color, 1 if s == "TP" else 2)
        cv2.putText(img, names[int(d["gcls"][j])], (int(b[0]), int(b[1]) - 3), 0, 0.4, color, 1)
    for b, c, s, p in zip(d["pbox"], d["pconf"], d["p_status"], d["pcls"]):
        if s == "TP": continue                                       # red = false positive
        cv2.rectangle(img, tuple(b[:2].astype(int)), tuple(b[2:].astype(int)), (0, 0, 255), 2)
        cv2.putText(img, f"{s}:{names[int(p)]} {c:.2f}", (int(b[0]), int(b[3]) + 12), 0, 0.4, (0, 0, 255), 1)
    return cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)

by_type = defaultdict(list)
for stem, d in per_image.items():
    for s in set(d["p_status"]) - {"TP"}: by_type[f"FP_{s}"].append(stem)
    for r in set(d["g_reason"].values()): by_type[f"FN_{r}"].append(stem)
for t, stems in by_type.items():
    (out / "gallery" / t).mkdir(parents=True, exist_ok=True)
    for stem in stems[:a.gallery_n]: cv2.imwrite(str(out / "gallery" / t / f"{stem}.jpg"), draw(stem, per_image[stem]))
print("\nSaved everything to", out)