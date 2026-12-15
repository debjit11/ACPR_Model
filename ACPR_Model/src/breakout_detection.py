import numpy as np


def breakout(df, x, end, edges, sign, project, height):
    """Require two closes across the same boundary. Stop at an apex."""
    if end + 2 >= len(df):
        return None
    checks = (
        [(sign, edges["neckline"])]
        if sign
        else [(1, edges["resistance"]), (-1, edges["support"])]
    )
    closes = df.close.to_numpy()
    for i in range(end + 1, min(len(df) - 1, end + 21)):
        if not sign and edges["support"](x[i + 1]) >= edges["resistance"](x[i + 1]):
            return None
        for side, line in checks:
            if side * (closes[i - 1] - line(x[i - 1])) > 0:
                continue
            if np.all(side * (closes[i : i + 2] - line(x[i : i + 2])) > 0):
                volume = None
                if "volume" in df and i >= 20:
                    baseline = df.volume.iloc[i - 20 : i].median()
                    if baseline > 0:
                        volume = bool(df.volume.iloc[i] > 1.5 * baseline)
                entry = float(closes[i + 1])
                stop = float(line(x[i + 1]) - side * 0.1 * height)
                target = float(line(x[i]) + side * height)
                levels = None
                if (
                    project
                    and min(entry, stop, target) > 0
                    and side * (target - entry) > 0
                ):
                    levels = dict(
                        entry=entry,
                        stop=stop,
                        target=target,
                        reward_to_risk=abs((target - entry) / (entry - stop)),
                    )
                return dict(
                    confirmed=True,
                    direction="bullish" if side > 0 else "bearish",
                    timestamp=df.index[i + 1].isoformat(),
                    index=i + 1,
                    volume_confirmed=volume,
                    hypothetical=levels,
                )
    return dict(confirmed=False)
