# CitrusVision — synthetic-data computer vision proof of concept

An **independent practice project** inspired by the engineering requirements of an AI fruit-sorting role. It is **not commissioned by or affiliated with** Harper Adams University or Karsten UK. No industrial robot is connected. There is no proof of real-world grading performance.

## What this demonstrates
1. **Computer vision:** synthetic image generation, HSV colour-space segmentation to localise fruit, object bounding boxes, preprocessing and classification; optional physical chessboard camera calibration.
2. **ML training:** supervised acceptable-vs-defective classification using patchwise image features and scikit-learn's gradient-boosting classifier, held-out data, confusion matrix, accuracy and class precision/recall.
3. **Blender + synthetic data:** a separate Blender 4.x generator renders 3D citrus mockups with a camera, lighting, defects, domain randomisation and automatic projected bounding-box annotation. The base trained model is trained on **2D synthetic images**, not Blender renders, unless you explicitly extend/replace the training process.

## Run (Windows PowerShell)
From the project directory:
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/generate_synthetic.py --out data --per-class 250
python scripts/train_evaluate.py --data data --out results
python scripts/predict.py --image data/test/defective/0000.png --model results/classifier.joblib --out results/prediction.png
```
For macOS/Linux substitute `python3 -m venv .venv`, `source .venv/bin/activate`, then `python3` if needed.

Outputs: `data/annotations.csv`, `results/metrics.json`, `results/classifier.joblib`, `results/prediction.png`. All benchmark metrics are on a **synthetic-only** held-out set. Do not interpret these metrics as achieved industrial accuracy or an independent real-image benchmark.

## Blender 4.x rendering demo
Download the free Blender desktop software and run from a shell with Blender on PATH:
```
blender -b -t 2 --python scripts/blender_render.py -- --out blender_data --count 40
```
The script creates 3D scene lighting, randomly placed orange spheres and simplified defect geometry, and exports `blender_data/*.png` and `annotations.csv`. Inspect 3D outputs for quality; the script demonstrates the mechanics of rendering and **automatic box annotation**, not validated photorealism. `blender_data` is a separate showcase; the default ML trainer does **not** load these files.

## Camera calibration (real physical activity)
1. Print a 9×6 **internal corner** chessboard (10×7 squares); measure the actual square size accurately (e.g. 25mm).
2. Take >=12 clear photos of the same flat board, from different positions and angles, with the whole board visible. Do not use generated chessboard imagery and claim physical calibration.
3. Put them in `calibration_photos/` and run:
```
python scripts/calibrate_camera.py --glob "calibration_photos/*.jpg" --cols 9 --rows 6 --square-mm 25
```
4. Inspect the returned camera intrinsic matrix, radial/tangential distortion and reprojection RMS error in `results/calibration.json`. A good result depends on photo quality and accurate board geometry.

## Portfolio evidence to save
- A screenshot showing generated images with acceptable and defective labels.
- Your actual `results/metrics.json`, including sample count, class precision and recall and confusion matrix.
- Prediction overlay and explanation of the difference between detection (heuristic location) and classification (learned label).
- A screenshot of Blender's scene and generated `blender_data/annotations.csv` (only if **you actually run Blender**).
- Calibration report (only if **you take and process physical camera photos**).
- Honest limitations and next experiments: unseen camera/background and product types, real-image validation, defect annotations, YOLO model if needed, larger Blender material/shading realism, sim-to-real gap, PLC/robot handshake design, line safety and timing.

## Job application phrasing (only after you've run and reviewed the relevant parts)
> Developed a self-directed citrus-grading computer-vision proof of concept in Python and OpenCV, generated automatically labelled synthetic images, trained and evaluated a supervised image classifier on an independent synthetic test split, and demonstrated fruit bounding-box localisation. Reported classification metrics transparently, distinguishing synthetic tests from production validation.

Optional **after running Blender**:
> Built a Blender scene-generation prototype with configurable camera, lighting, fruit geometry and defect variations, exporting rendered images with automatically calculated bounding-box labels.

Optional **after collecting calibration photos**:
> Calibrated a physical camera using multiple chessboard images and OpenCV, recording intrinsic parameters, distortion coefficients and reprojection error.

## Honest project boundaries
- Simplified oranges with designed defect patterns make synthetic-only classification easier than actual industry conditions.
- Current baseline learns 2D synthetic graphics, and its detector is a colour-threshold heuristic; neither is a trained production-ready detector.
- In Blender, defects are only mock visual markers, not realistic citrus pathology. Generated boxes are geometric, and should be visually inspected.
- The project does not include DEM, a real pick-and-place robot, PLC interlocks or system throughput validation. These are future engineering stages.
