import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".ultralytics").resolve()))
NAMES = "head_and_shoulders inverse_head_and_shoulders double_top double_bottom ascending_triangle descending_triangle symmetrical_triangle rising_wedge falling_wedge flag pennant".split()
