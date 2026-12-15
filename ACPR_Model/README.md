# ACPR inference package

Keep this folder together. It includes the trained YOLO11 Nano detector for 11 candlestick patterns. No training dataset is required.

## Setup

Open PowerShell inside ACPR_Model. Use Python 3.13 on Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For the original NVIDIA configuration, install the CUDA wheels inside the environment before installing requirements.

```powershell
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
```

## Test a chart

Put your own chart.png next to predict.py or supply its full path.

```powershell
python predict.py --source chart.png --screenshot --conf 0.35
python predict.py --source chart.png --device cpu --output results_cpu
```

Use --screenshot for surrounding menus and panels. Omit it for an already cropped chart. The default outputs are results/detected_patterns.png and results/detections.json. An empty list means no detection passed the threshold.

## Python interface

```python
from src.detector import Detector

detector = Detector("models/best.pt")
annotated_bgr, detections = detector.predict("chart.png", screenshot=True)
```

Load once and reuse. Inputs can also be uint8 BGR arrays. If your app runs elsewhere, add this directory to its Python import path and provide the absolute checkpoint path.

The model was trained on synthetic charts. Check geometry_valid before using estimated lines. Confidence is a detector score, not a forecast. Review [Ultralytics licensing](https://www.ultralytics.com/license) before redistribution or deployment.
