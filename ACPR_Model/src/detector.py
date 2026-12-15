from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from . import NAMES
from .chart_generator import validate, chart
from .pattern_geometry import analyze
from .trendline_detection import candles
from .visualization import render
from .preprocessing import chart_region


def load(source):
    if isinstance(source, np.ndarray):
        image = source
    else:
        image = cv2.imdecode(np.fromfile(source, np.uint8), cv2.IMREAD_COLOR)
    if (
        image is None
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 16
    ):
        raise ValueError("Expected an 8-bit BGR image")
    return np.ascontiguousarray(image)


class Detector:
    def __init__(self, model="models/best.pt", device=None):
        if not Path(model).is_file():
            raise FileNotFoundError(model)
        self.model = YOLO(str(model))
        self.device = device
        if list(self.model.names.values()) != NAMES:
            raise ValueError(
                "Use an ACPR checkpoint with the verified 11-class mapping"
            )

    def predict(self, source=None, ohlcv=None, mapping=None, dark=False, **options):
        if ohlcv is not None:
            ohlcv = validate(ohlcv)
            if source is None:
                source, mapping = chart(ohlcv, dark)
            elif mapping is None:
                raise ValueError("External chart requires Mapping calibration")
        return next(self.batch([source], ohlcv=ohlcv, mapping=mapping, **options))

    def batch(
        self,
        sources,
        batch_size=4,
        conf=0.35,
        iou=0.5,
        imgsz=640,
        ohlcv=None,
        mapping=None,
        advanced=False,
        screenshot=False,
        **style,
    ):
        if batch_size < 1 or not 0 <= conf <= 1 or not 0 <= iou <= 1:
            raise ValueError("Invalid batch size or threshold")
        if ohlcv is not None and (len(sources) != 1 or mapping is None):
            raise ValueError("Use predict for calibrated charts")
        for i in range(0, len(sources), batch_size):
            images = [load(p) for p in sources[i : i + batch_size]]
            regions = [
                chart_region(im)
                if screenshot and ohlcv is None
                else (0, 0, im.shape[1], im.shape[0])
                for im in images
            ]
            views = [
                np.ascontiguousarray(im[t:b, left:r])
                for im, (left, t, r, b) in zip(images, regions)
            ]
            results = self.model.predict(
                views,
                conf=conf,
                iou=iou,
                agnostic_nms=True,
                imgsz=imgsz,
                device=self.device,
                verbose=False,
            )
            for image, view, region, result in zip(
                images, views, regions, results, strict=True
            ):
                detections = []
                left, t, _, _ = region
                ext = None
                if ohlcv is None and len(result.boxes):
                    ext = candles(view) + np.array([[left], [-t], [-t]])
                for row in result.boxes.data.cpu().tolist():
                    box, score, k = row[:4], row[4], int(row[5])
                    box = [v + offset for v, offset in zip(box, (left, t, left, t))]
                    geometry = analyze(k, box, image, ohlcv, mapping, advanced, ext)
                    detections.append(
                        dict(
                            pattern=NAMES[k],
                            class_id=k,
                            confidence=score,
                            box=box,
                            inference_region=list(region),
                            **geometry,
                        )
                    )
                yield render(image, detections, **style), detections
