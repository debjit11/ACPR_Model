import numpy as np

from .trendline_detection import candles, fit_edges, reversal
from .breakout_detection import breakout


def pole(mid, start, span, length):
    # Look immediately before consolidation for a sustained impulse.
    if start < 4:
        return
    segment = mid[max(0, start - max(5, length // 2)) : start + 1]
    change = segment[-1] - segment[0]
    if abs(change) > span * 0.85 and abs(change) > 0.68 * np.sum(abs(np.diff(segment))):
        return start - len(segment) + 1, "bullish" if change > 0 else "bearish"


def analyze(kind, box, image, df=None, mapping=None, advanced=False, extracted=None):
    result = dict(
        geometry_details={"reason": "Insufficient candle evidence"},
        direction=None,
        geometry_valid=None,
        trendlines=None,
        start=None,
        end=None,
        support=None,
        resistance=None,
        breakout=None,
        subtype=None,
        geometry_source="ohlcv" if df is not None else "approximate_pixels",
    )
    if df is None:
        x, h, lows = candles(image) if extracted is None else extracted

        def y(v):
            return -v
    else:
        if not (
            0 <= mapping.left < mapping.right < image.shape[1]
            and 0 <= mapping.top < mapping.bottom < image.shape[0]
        ):
            raise ValueError("Mapping is outside image")
        x, h, lows = mapping.x(len(df)), df.high.to_numpy(), df.low.to_numpy()
        y = mapping.y

    def point(a, b):
        return [round(float(a), 2), round(float(y(b)), 2)]

    left, top, right, bottom = box
    mask = (x >= left) & (x <= right)
    if df is None:
        mask &= (-h <= bottom) & (-lows >= top)
    ids = np.flatnonzero(mask)
    details = result["geometry_details"]
    details["candle_count"] = len(ids)
    if not len(ids):
        return result
    start, end = ids[0], ids[-1]
    if df is not None:
        result.update(start=df.index[start].isoformat(), end=df.index[end].isoformat())
    if len(ids) < 9:
        return result
    xs, hi, lo = x[ids], h[ids], lows[ids]
    span = hi.max() - lo.min()
    if span <= 0:
        return result
    result["geometry_valid"] = False
    details["reason"] = "Reversal pivots or neckline unsupported"
    sign = 0
    lines = {}
    if kind < 4:
        fit = reversal(xs, hi, lo, kind)
        if not fit:
            return result
        edges, pivots, orientation = fit
        sign = -orientation
        lines["pivots"] = [point(*p) for p in pivots]
    else:
        edges = fit_edges(xs, hi, lo, kind, diagnostics=details)
        if not edges:
            if details["reason"].startswith("Too few"):
                result["geometry_valid"] = None
            return result
    if kind in (9, 10):
        mid = (h + lows) / 2
        impulse = pole(mid, start, span, len(ids))
        if impulse:
            i, direction = impulse
            lines["pole"] = [point(x[k], mid[k]) for k in (i, start)]
            result.update(
                direction=direction,
                subtype=(
                    ("Bull Flag" if direction == "bullish" else "Bear Flag")
                    if kind == 9
                    else direction.title() + " Pennant"
                ),
            )
    for name, line in edges.items():
        lines[name] = [point(t, line(t)) for t in (xs[0], xs[-1])]
        if df is not None:
            key = (
                ("support" if sign < 0 else "resistance")
                if name == "neckline"
                else name
            )
            result[key] = float(line(xs[-1]))
    result.update(geometry_valid=True, trendlines=lines)
    details["reason"] = None
    if df is not None:
        event = breakout(df, x, end, edges, sign, advanced, span)
        if event and event["confirmed"]:
            i = event.pop("index")
            event["point"] = point(x[i], df.close.iloc[i])
            result["direction"] = event["direction"]
            if event["hypothetical"]:
                event["level_y"] = {
                    k: float(y(v))
                    for k, v in event["hypothetical"].items()
                    if k != "reward_to_risk"
                }
        result["breakout"] = event
    return result
