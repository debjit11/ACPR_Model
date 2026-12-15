"""Linear price scale and equally spaced candles. Endpoints denote candle centers."""

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Mapping:
    left: float
    top: float
    right: float
    bottom: float
    minimum: float
    maximum: float

    def __post_init__(self):
        if not (
            self.left < self.right
            and self.top < self.bottom
            and self.minimum < self.maximum
        ):
            raise ValueError("Invalid chart calibration")

    def y(self, value):
        return self.bottom - (value - self.minimum) * (self.bottom - self.top) / (
            self.maximum - self.minimum
        )

    def x(self, n):
        return np.linspace(self.left, self.right, n)


def validate(df):
    df = df.copy()
    df.columns = df.columns.str.lower()
    if "timestamp" in df:
        df = df.set_index("timestamp")
    if not isinstance(df.index, pd.DatetimeIndex):
        if pd.api.types.is_numeric_dtype(df.index):
            raise ValueError("Supply timestamps")
        df.index = pd.to_datetime(df.index, errors="raise")
    cols = ["open", "high", "low", "close"] + (["volume"] if "volume" in df else [])
    df = df[cols].astype(float)
    if (
        len(df) < 2
        or not df.index.is_monotonic_increasing
        or not df.index.is_unique
        or not np.isfinite(df.values).all()
        or (df.high < df[["open", "close", "low"]].max(axis=1)).any()
        or (df.low > df[["open", "close", "high"]].min(axis=1)).any()
        or ("volume" in df and (df.volume < 0).any())
    ):
        raise ValueError("Expected finite chronological OHLC(V) candles")
    return df


def chart(df, dark=False):
    df = validate(df)
    pad = max(float(df.high.max() - df.low.min()) * 0.06, 1e-6)
    m = Mapping(
        16, 16, 1190, 680, float(df.low.min() - pad), float(df.high.max() + pad)
    )
    im = np.full((720, 1280, 3), (34, 24, 17) if dark else (255, 255, 255), np.uint8)
    ink = (202, 188, 172) if dark else (95, 80, 64)
    for v in np.linspace(m.minimum, m.maximum, 7):
        y = round(m.y(v))
        cv2.line(im, (0, y), (1200, y), (55, 45, 35) if dark else (247, 244, 241))
        cv2.putText(im, f"{v:.2f}", (1203, y + 4), 0, 0.42, ink, 1, cv2.LINE_AA)
    width = max(1, int(390 / len(df)))
    for x, row in zip(m.x(len(df)), df.itertuples()):
        x = round(x)
        color = (134, 156, 0) if row.close >= row.open else (77, 62, 244)
        cv2.line(im, (x, round(m.y(row.high))), (x, round(m.y(row.low))), color)
        cv2.rectangle(
            im,
            (x - width, round(m.y(row.open))),
            (x + width, round(m.y(row.close))),
            color,
            -1,
        )
    for x, t in zip((16, 1040), (df.index[0], df.index[-1])):
        cv2.putText(im, str(t)[:16], (x, 705), 0, 0.5, ink, 1, cv2.LINE_AA)
    return im, m
