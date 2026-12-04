# Surface Defect Detection with Error Analysis

Detecting steel surface defects with YOLOv8, then going beyond raw mAP to find out **why the model fails** and which data/augmentation changes fix it.

<!-- TODO: add a demo GIF or an image from reports/figures/ here -->
<!-- ![demo](reports/figures/demo.gif) -->

## Why this project

A single mAP score hides *where* and *why* a detector fails. This project builds a repeatable loop:

**baseline → standard metrics → error analysis → stress tests → targeted fix → re-measure**

Every augmentation experiment is tied to a failure observed in the analysis, not to guessing.

## Dataset

[NEU-DET](http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/) steel surface defect dataset:

- 1,800 grayscale images (200×200), 6 defect classes, about 300 per class
- Classes: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`
- Annotations in Pascal VOC XML, converted to YOLO format by `src/prepare_data.py`
- Stratified, seeded split: 70% train / 15% val / 15% test

The dataset is not included in this repo. Download it separately and place it in `data/raw/`.

## Tech stack

Python, PyTorch, Ultralytics YOLOv8, OpenCV, NumPy, Pandas, Matplotlib, PyYAML, Google Colab, Git

## Project structure

```
defect-detection-error-analysis/
├── configs/            # one YAML per experiment (baseline, fixes)
├── data/               # raw / processed / stress sets (not tracked)
├── src/
│   ├── prepare_data.py   # VOC XML -> YOLO format + stratified split
│   ├── eda.py            # class balance, box sizes, brightness/blur
│   ├── train.py          # config-driven training
│   ├── evaluate.py       # mAP, precision, recall, per-class AP
│   ├── error_analysis.py # error taxonomy, sliced recall, failure galleries
│   ├── stress_test.py    # synthetic blur/dark/noise robustness test
│   ├── compare.py        # experiment comparison tables
│   ├── demo_video.py     # per-frame inference with OpenCV
│   └── utils.py          # IoU and label-loading helpers
├── reports/            # metrics, plots, galleries, figures
└── requirements.txt
```

## Approach

1. **Data prep:** convert annotations to YOLO format, with a seeded stratified split so every class appears in every split and results are reproducible.
2. **EDA:** inspect class balance, object size, and brightness/blur distributions to form hypotheses before training.
3. **Baseline:** YOLOv8s fine-tuned from COCO-pretrained weights with default settings. This is the control.
4. **Standard evaluation:** mAP@50, mAP@50-95, precision, recall, per-class AP.
5. **Error analysis:** every prediction is greedily matched to ground truth by confidence (IoU ≥ 0.5) and labeled with an error type.
6. **Stress tests:** the test set is synthetically corrupted (blur, darkness, noise, low resolution) with labels unchanged to measure robustness.
7. **Controlled experiments:** one change per experiment, defined in a YAML config, compared against the baseline.

### Error taxonomy

| Type | Meaning |
|---|---|
| `duplicate` (FP) | Same object detected twice |
| `class_confusion` (FP) | Right location, wrong class |
| `localization` (FP) | Right class, weak overlap (IoU 0.1 to 0.5) |
| `background` (FP) | Detection with no real object |
| `misclassified` (FN) | Defect found but labeled as the wrong class |
| `poor_localization` (FN) | Something nearby, but IoU too low |
| `missed_entirely` (FN) | No detection at all |

Recall is also sliced by object size, image blur (variance of the Laplacian), brightness, contrast, and box overlap.

## Results

> Results below are from `TODO: N` epochs on `TODO: GPU`, seed `TODO`. Test split.

### Detection metrics

| Experiment | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| baseline | TODO | TODO | TODO | TODO |
| exp_lighting | TODO | TODO | TODO | TODO |

### Robustness (mAP50-95 under corruption)

| Experiment | clean | gaussian_blur | motion_blur | dark | bright | noise | low_res |
|---|---|---|---|---|---|---|---|
| baseline | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| exp_lighting | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

## Error analysis

<!-- Copy images into reports/figures/ so they're committed -->
<!-- ![error types](reports/figures/error_types.png) -->
<!-- ![recall slices](reports/figures/recall_slices.png) -->

**Key findings** (fill in from your outputs):

- Weakest class: `TODO` (AP = TODO)
- Most common error type: `TODO` (TODO occurrences)
- Recall on low-contrast vs high-contrast images: `TODO` vs `TODO`
- Most confused class pair: `TODO` mistaken for `TODO`
- Largest robustness drop: `TODO` (TODO mAP points)

**What the failure galleries showed:** TODO (1 to 3 sentences, e.g. label ambiguity, low-contrast defects, boundary uncertainty).

## What fixed what

| Failure observed | Evidence | Change tried | Effect |
|---|---|---|---|
| TODO (e.g. low-contrast misses) | TODO (e.g. recall 0.xx vs 0.xx) | `hsv_v: 0.6`, `hsv_s: 0.8` | TODO |
| TODO | TODO | `scale: 0.7`, `mixup: 0.15` | TODO |

If a change did not help, say so here. A negative result with an explanation is still a result.

## Reproduce

```bash
git clone https://github.com/<your-username>/defect-detection-error-analysis.git
cd defect-detection-error-analysis
pip install -r requirements.txt

# place NEU-DET in data/raw/, then:
python src/prepare_data.py
python src/eda.py

python src/train.py --config configs/baseline.yaml --name baseline
python src/evaluate.py --weights runs/baseline/weights/best.pt --name baseline
python src/error_analysis.py --weights runs/baseline/weights/best.pt --name baseline
python src/stress_test.py --weights runs/baseline/weights/best.pt --name baseline

# run an experiment
python src/train.py --config configs/exp_lighting.yaml --name exp_lighting
python src/evaluate.py --weights runs/exp_lighting/weights/best.pt --name exp_lighting
python src/error_analysis.py --weights runs/exp_lighting/weights/best.pt --name exp_lighting
python src/stress_test.py --weights runs/exp_lighting/weights/best.pt --name exp_lighting

# compare
python src/compare.py > reports/results.md
```

A GPU is recommended (a free Google Colab T4 works).

## Limitations

- NEU-DET is small and clean, so results may not transfer to a real production line.
- Single seed per experiment; small differences may be noise. Multiple seeds with mean ± std would be more reliable.
- Blur, brightness, and contrast are measured per image, not per object.
- Synthetic corruptions are only proxies for real-world degradation.
- The error taxonomy thresholds (for example, IoU 0.1 for localization errors) are design choices, not standards.
- Error analysis was run on the test split; a stricter workflow would diagnose on validation and use test once at the end.
- Few overlapping boxes in this dataset, so the overlap slice has limited samples.

## Future work

- Compare against a torchvision Faster R-CNN using the same error-analysis code
- Blur/noise augmentation with Albumentations
- Hard-negative (defect-free) images to reduce background false positives
- Multi-seed runs with confidence intervals
- Gradio/Streamlit demo and ONNX export

## License

MIT