import cv2
import numpy as np
from scipy.signal import find_peaks
from .preprocessing import color_mask


def candles(image):
    """Estimate wick extents from separate red/green/teal candle columns."""
    mask = color_mask(image)
    # Thin horizontal price guides can connect otherwise separate candle bodies.
    dense = np.flatnonzero(mask.mean(axis=1) > 0.30)
    for stripe in np.split(dense, np.flatnonzero(np.diff(dense) > 1) + 1):
        if 0 < len(stripe) <= 2:
            mask[stripe] = False
    columns = np.flatnonzero(mask.any(axis=0))
    result = []
    for group in np.split(columns, np.where(np.diff(columns) > 1)[0] + 1):
        if not len(group) or len(group) > image.shape[1] * 0.05:
            continue
        rows = np.flatnonzero(mask[:, group].any(axis=1))
        if len(rows) < 2 or np.diff(rows).max() > 3:
            continue
        result.append([group.mean(), -float(rows.min()), -float(rows.max())])
    if len(result) < 12:
        # Fallback for outlines and dashed guides. Avoid treating price labels as bars.
        stats = cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2][1:]
        bodies = sorted(
            (x + (w - 1) / 2, -float(y), -float(y + h - 1))
            for x, y, w, h, a in stats
            if 3 <= w <= image.shape[1] * 0.05 and h >= 3 and a >= 0.5 * h * w
        )
        if len(bodies) >= 12:
            gaps = np.diff([b[0] for b in bodies])
            step = np.median(gaps)
            if step >= 4 and np.mean(abs(gaps - step) < 0.25 * step) > 0.60:
                result = bodies
    return np.asarray(result).reshape(-1, 3).T


def swings(high, low):
    prominence = (high.max() - low.min()) * 0.065
    return [
        find_peaks(a, prominence=prominence, distance=max(2, len(a) // 12))[0]
        for a in (high, -low)
    ]


def fit_edges(x, hi, lo, kind, *, diagnostics=None):
    # Use dominant turns for boundaries. Small counter-moves bias slopes inward.
    span = hi.max() - lo.min()
    turns = swings(hi, lo)
    fit = _edges(x, hi, lo, kind, turns, diagnostics)
    if not fit and max(map(len, turns)) >= 3:
        major = [
            find_peaks(v, prominence=0.13 * span, distance=max(2, len(v) // 10))[0]
            for v in (hi, -lo)
        ]
        if min(map(len, major)) >= 2:
            turns = major
            fit = _edges(x, hi, lo, kind, turns, diagnostics)
    if diagnostics is not None:
        diagnostics.update(swing_highs=len(turns[0]), swing_lows=len(turns[1]))
    return fit


def _edges(x, hi, lo, kind, turns, diagnostics):
    span = hi.max() - lo.min()
    lines = []
    for series, indices, sign in zip((hi, lo), turns, (1, -1)):
        if len(indices) < 2 or np.ptp(x[indices]) < 0.28 * np.ptp(x):
            if diagnostics is not None:
                diagnostics["reason"] = "Too few well-separated swing points"
            return
        line = np.poly1d(np.polyfit(x[indices], series[indices], 1))
        residual = sign * (series - line(x))
        if (
            np.max(abs(residual[indices])) > 0.13 * span
            or np.mean(residual > 0.10 * span) > 0.12
        ):
            if diagnostics is not None:
                diagnostics["reason"] = "Swing points do not fit consistent boundaries"
            return
        lines.append(line)
    a, b = lines
    start, end = x[0], x[-1]
    w0, w1 = [a(i) - b(i) for i in (start, end)]
    if min(w0, w1) <= 0:
        if diagnostics is not None:
            diagnostics["reason"] = "Fitted boundaries cross inside the detection"
        return
    u, d = [(line(end) - line(start)) / span for line in lines]
    converges = w1 < 0.83 * w0
    valid = {
        4: abs(u) < 0.12 and d > 0.15,
        5: u < -0.15 and abs(d) < 0.12,
        6: u < -0.08 and d > 0.08,
        7: d > u > 0.06,
        8: u < d < -0.06,
        9: abs(u - d) < 0.13 and abs(w1 - w0) < 0.25 * w0,
        10: u < -0.06 and d > 0.06,
    }
    if valid[kind] and (kind == 9 or converges):
        return {"resistance": a, "support": b}
    if diagnostics is not None:
        diagnostics["reason"] = (
            "Boundary slopes or convergence disagree with the detected class"
        )


def reversal(x, hi, lo, kind):
    sign = 1 if kind in (0, 2) else -1
    top, base = (hi, lo) if sign == 1 else (-lo, -hi)
    peaks = swings(top, base)[0]
    n = 3 if kind < 2 else 2
    span = top.max() - base.min()
    if len(peaks) < n:
        return
    p = np.sort(peaks[np.argsort(top[peaks])[-n:]])
    if abs(top[p[0]] - top[p[-1]]) > 0.18 * span or np.ptp(x[p]) < 0.3 * np.ptp(x):
        return
    if n == 3 and top[p[1]] - max(top[p[0]], top[p[2]]) < 0.1 * span:
        return
    troughs = []
    for i, j in zip(p, p[1:]):
        t = i + 1 + base[i + 1 : j].argmin()
        if min(top[i], top[j]) - base[t] < 0.2 * span:
            return
        troughs.append(t)
    neck = np.poly1d(np.polyfit(x[troughs], sign * base[troughs], n - 2))
    pivots = sorted(
        [(x[i], sign * top[i]) for i in p] + [(x[i], sign * base[i]) for i in troughs]
    )
    return {"neckline": neck}, pivots, sign
