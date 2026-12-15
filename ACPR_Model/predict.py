import argparse
import json
from pathlib import Path
import cv2
import pandas as pd
from src.detector import Detector
from src.chart_generator import Mapping


def save(folder, result):
    image, detections = result
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", image)[1].tofile(folder / "detected_patterns.png")
    (folder / "detections.json").write_text(
        json.dumps(detections, indent=2, allow_nan=False)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", nargs="+")
    p.add_argument("--ohlcv")
    p.add_argument("--mapping", type=float, nargs=6)
    p.add_argument("--model", default="models/best.pt")
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--device")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--dark", action="store_true")
    p.add_argument(
        "--screenshot",
        action="store_true",
        help="Try isolating a chart surrounded by interface panels",
    )
    keys = (
        "boxes",
        "confidence",
        "lines",
        "shading",
        "breakouts",
        "summary",
        "advanced",
    )
    for key in keys:
        p.add_argument(
            "--" + key,
            action=argparse.BooleanOptionalAction,
            default=key not in ("summary", "advanced"),
        )
    a = p.parse_args()
    opts = {k: vars(a)[k] for k in (*keys, "conf", "iou", "imgsz", "screenshot")}
    if not a.source and not a.ohlcv:
        p.error("Provide --source or --ohlcv")
    detector = Detector(a.model, a.device)
    if a.ohlcv:
        if a.source and len(a.source) > 1:
            p.error("One chart per OHLCV file")
        save(
            a.output,
            detector.predict(
                a.source[0] if a.source else None,
                pd.read_csv(a.ohlcv),
                Mapping(*a.mapping) if a.mapping else None,
                a.dark,
                **opts,
            ),
        )
    else:
        for i, result in enumerate(detector.batch(a.source, a.batch, **opts)):
            folder = (
                a.output
                if len(a.source) == 1
                else a.output / f"{i:04d}_{Path(a.source[i]).stem}"
            )
            save(folder, result)


if __name__ == "__main__":
    main()
