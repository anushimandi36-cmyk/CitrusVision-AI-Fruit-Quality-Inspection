# CitrusVision: synthetic-data computer vision for fruit quality inspection

A self-directed proof of concept that explores how a vision system could sort citrus fruit into **acceptable** and **defective** before it reaches a robotic handling line. It covers synthetic data generation, fruit localisation, supervised classification, Blender-rendered training scenes and camera calibration.

> This is an independent practice project, not affiliated with or commissioned by any company or university. No industrial robot is connected, and the results below come from synthetic data only, not real-world grading.

## What it demonstrates

- **Computer vision:** synthetic image generation, HSV colour-space segmentation to localise fruit, bounding boxes, preprocessing and classification. Optional chessboard camera calibration with a physical camera.
- **Machine learning:** supervised acceptable-versus-defective classification using patch-wise image features and scikit-learn's gradient boosting classifier, evaluated on a held-out split with a confusion matrix, accuracy and per-class precision and recall.
- **Blender and synthetic data:** a separate Blender 4.x script renders 3D citrus scenes with a camera, lighting, mock defects, domain randomisation and automatic projected bounding-box labels.

## Results

All figures come from `results/metrics.json`. They are measured on a **held-out set of 124 synthetic 2D images**, not real fruit.

| Metric | Acceptable | Defective |
|---|---|---|
| Precision | 1.00 | 0.94 |
| Recall | 0.94 | 1.00 |
| F1-score | 0.97 | 0.97 |

**Overall accuracy: 96.8%** (120 of 124 correct). The four errors were acceptable fruit flagged as defective, and no defective fruit was missed:

| | Predicted acceptable | Predicted defective |
|---|---|---|
| **Actual acceptable** | 58 | 4 |
| **Actual defective** | 0 | 62 |

Example outputs are in `results/prediction.png` and `results/acceptable_prediction.png`.

## Project structure

| Path | Contents |
|---|---|
| `scripts/generate_synthetic.py` | Generates labelled 2D synthetic citrus images |
| `scripts/train_evaluate.py` | Trains the classifier and writes metrics |
| `scripts/predict.py` | Runs a prediction and draws the overlay |
| `scripts/blender_render.py` | Renders 3D scenes with automatic box labels (Blender 4.x) |
| `scripts/calibrate_camera.py` | Chessboard camera calibration with OpenCV |
| `data/` | Generated images and `annotations.csv` |
| `results/` | Metrics and example predictions |

## Run it (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/generate_synthetic.py --out data --per-class 250
python scripts/train_evaluate.py --data data --out results
python scripts/predict.py --image data/test/defective/0000.png --model results/classifier.joblib --out results/prediction.png
```

On macOS or Linux, use `python3 -m venv .venv` and `source .venv/bin/activate`.

### Blender rendering demo

With Blender 4.x on your PATH:

```bash
blender -b -t 2 --python scripts/blender_render.py -- --out blender_data --count 40
```

This creates lit 3D scenes with randomly placed oranges and simplified defect geometry, and exports images with `annotations.csv`. It shows the mechanics of rendering and automatic labelling. It is not validated photorealism, and the default trainer does not use these renders.

### Camera calibration

1. Print a chessboard with 9×6 internal corners and measure the real square size (for example 25 mm).
2. Take at least 12 clear photos of the board from different positions and angles.
3. Put them in `calibration_photos/` and run:

```bash
python scripts/calibrate_camera.py --glob "calibration_photos/*.jpg" --cols 9 --rows 6 --square-mm 25
```

The camera matrix, distortion coefficients and reprojection error are saved to `results/calibration.json`.

## Limitations

- Simplified synthetic oranges with designed defect patterns are much easier to classify than real fruit on a real line.
- Localisation is a colour-threshold heuristic, not a trained detector.
- Blender defects are visual markers, not realistic citrus pathology, and rendered boxes should be checked by eye.
- There is no robot, PLC interlock, throughput testing or line safety design.

## Next steps

- Validate on real photographs with different cameras, backgrounds and fruit varieties.
- Annotate real defects and train a detector such as YOLO.
- Improve Blender materials to narrow the gap between simulation and reality.
- Design the hand-off between the vision system and a robot or PLC, including timing and safety.

---

Maria Anush Kumar Imandi · MSc Advanced Robotics (Distinction), Queen Mary University of London
