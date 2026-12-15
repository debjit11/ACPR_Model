"""Conservative crop of a single price panel. Coordinates always refer to original pixels."""

import cv2
import numpy as np


def color_mask(image):
    hue, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    return (
        (sat > 85)
        & (val > 75)
        & ((hue < 12) | (hue > 167) | ((hue > 33) & (hue < 101)))
    )


def chart_region(image):
    h, w = image.shape[:2]
    full = (0, 0, w, h)
    if min(w, h) < 160:
        return full
    mask = color_mask(image)
    # Skip borderless charts with candle pixels already reaching both sides.
    stats = cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2][1:]
    x, y, b, d, area = stats.T
    cols = x[(b <= 0.04 * w) & (area >= 6) & (d >= 3)]
    if len(cols) and cols.min() < 0.035 * w and cols.max() > 0.85 * w:
        return full
    usable = (
        (b >= 2)
        & (b <= w * 0.04)
        & (d >= 4)
        & (d < h * 0.48)
        & (area >= 8)
        & (d >= 0.65 * b)
    )
    bars = stats[usable]
    if len(bars) < 16:
        return full
    bars = bars[bars[:, 0].argsort()]
    groups = np.split(
        bars, np.flatnonzero(np.diff(bars[:, 0]) > max(38, 0.055 * w)) + 1
    )
    group = max(groups, key=lambda g: np.ptp(g[:, 0]))
    x, y, b, d, _ = group.T
    if len(x) < 16 or np.ptp(x) < 0.38 * w or np.ptp(y) < 0.09 * h:
        return full
    # Discard a separate histogram only if many components share one baseline.
    bottom = y + d
    common = np.bincount(bottom).argmax()
    keep = abs(bottom - common) > 2
    if (
        common > 0.65 * h
        and (~keep).sum() >= 12
        and keep.sum() >= 16
        and np.ptp(x[keep]) > 0.4 * w
    ):
        x, y, b, d = x[keep], y[keep], b[keep], d[keep]
    if np.ptp(x) > 0.84 * w and np.ptp(y) > 0.53 * h:
        return full
    px = int(np.ptp(x) * 0.06)
    py = int(max(0.08 * np.ptp(x), 0.12 * np.ptp(y)))
    box = (
        max(0, int(x.min()) - px),
        max(0, int(y.min()) - py),
        min(w, int((x + b).max()) + px),
        min(h, int((y + d).max()) + py),
    )
    left, t, r, s = box
    return box if (r - left) * (s - t) < 0.83 * w * h else full
