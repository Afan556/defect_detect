import json
from pathlib import Path

metrics = {p.stem: json.load(open(p)) for p in sorted(Path("reports/metrics").glob("*.json"))}
print("| Experiment | mAP50 | mAP50-95 | Precision | Recall |\n|---|---|---|---|---|")
for k, m in metrics.items():
    print(f"| {k} | {m['map50']:.3f} | {m['map50_95']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} |")

stress = {p.stem: json.load(open(p)) for p in sorted(Path("reports/stress").glob("*.json"))}
if stress:
    perturbs = list(next(iter(stress.values())))
    print("\n| Experiment | " + " | ".join(perturbs) + " |\n|---|" + "---|" * len(perturbs))
    for k, s in stress.items():
        print(f"| {k} | " + " | ".join(f"{s[p]['map50_95']:.3f}" for p in perturbs) + " |")