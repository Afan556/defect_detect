"""Convert NEU-DET (VOC XML) -> YOLO format with a stratified train/val/test split."""
import random, shutil, xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
import yaml

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
RAW, OUT = Path("data/raw"), Path("data/processed")
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
random.seed(42)

images = {p.stem: p for p in RAW.rglob("*.jpg")}
pairs = [(images[x.stem], x) for x in RAW.rglob("*.xml") if x.stem in images]
print(f"Found {len(pairs)} image/annotation pairs")

# Stratify by defect type (taken from the filename prefix, e.g. crazing_12)
by_class = defaultdict(list)
for img, xml in pairs:
    by_class[img.stem.rsplit("_", 1)[0]].append((img, xml))

def to_yolo(xml_path):
    root = ET.parse(xml_path).getroot()
    w = float(root.find("size/width").text); h = float(root.find("size/height").text)
    lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in CLASSES:
            print("Unknown class", name); continue
        b = obj.find("bndbox")
        x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        lines.append(f"{CLASSES.index(name)} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
    return lines

for split in SPLITS:
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

for cls, items in by_class.items():
    random.shuffle(items)
    n = len(items); n_tr = int(n * SPLITS["train"]); n_va = int(n * SPLITS["val"])
    chunks = {"train": items[:n_tr], "val": items[n_tr:n_tr+n_va], "test": items[n_tr+n_va:]}
    for split, chunk in chunks.items():
        for img, xml in chunk:
            shutil.copy(img, OUT / "images" / split / img.name)
            (OUT / "labels" / split / f"{img.stem}.txt").write_text("\n".join(to_yolo(xml)))

yaml.safe_dump({"path": str(OUT.resolve()), "train": "images/train", "val": "images/val",
                "test": "images/test", "names": dict(enumerate(CLASSES))},
               open(OUT / "data.yaml", "w"), sort_keys=False)
print("Done ->", OUT)