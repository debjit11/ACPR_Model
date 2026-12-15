import cv2
import numpy as np


def render(
    image,
    detections,
    boxes=True,
    confidence=True,
    lines=True,
    shading=True,
    breakouts=True,
    summary=False,
):
    out = image.copy()
    h, w = out.shape[:2]
    scale = max(0.35, min(1, w / 2100))
    thick = max(1, round(scale * 3))
    aa = cv2.LINE_AA

    def tag(text, x, y, color):
        size = min(scale, (w - 12) / max(1, cv2.getTextSize(text, 0, 1, 1)[0][0]))
        (tw, th), _ = cv2.getTextSize(text, 0, size, 1)
        x, y = max(0, min(x, w - tw - 12)), max(th + 10, min(h - 4, y))
        cv2.rectangle(out, (x, y - th - 9), (x + tw + 11, y + 3), color, -1)
        cv2.putText(out, text, (x + 5, y - 4), 0, size, (255, 255, 255), 1, aa)

    for d in detections:
        a, b, c, e = map(round, d["box"])
        color = {"bullish": (104, 116, 1), "bearish": (83, 48, 193)}.get(
            d["direction"], (191, 91, 36)
        )
        paths = {
            k: np.rint(v).astype(np.int32) for k, v in (d["trendlines"] or {}).items()
        }
        if shading and paths:
            poly = (
                paths["pivots"]
                if "pivots" in paths
                else np.vstack((paths["resistance"], paths["support"][::-1]))
            )
            overlay = out.copy()
            cv2.fillPoly(overlay, [poly], color)
            cv2.addWeighted(overlay, 0.14, out, 0.86, 0, out)
        if boxes:
            cv2.rectangle(out, (a, b), (c, e), color, 1, aa)
        if lines:
            for name, path in paths.items():
                cv2.polylines(out, [path], False, color, thick, aa)
                if name == "pivots":
                    for i, p in enumerate(path):
                        cv2.circle(out, p, 4, color, -1, aa)
                        if i % 2 == 0:
                            label = (
                                ("S", "H", "S")[i // 2]
                                if len(path) == 5
                                else str(1 + i // 2)
                            )
                            tag(label, int(p[0]), int(p[1]) - 6, color)
        event = d["breakout"]
        if breakouts and event and event["confirmed"]:
            x, y = map(round, event["point"])
            cv2.drawMarker(out, (x, y), color, cv2.MARKER_DIAMOND, 16, 3, aa)
            volume = event["volume_confirmed"]
            tag(
                event["direction"].title() + " break" + (" / volume" if volume else ""),
                x,
                y - 12,
                color,
            )
            if event["hypothetical"]:
                for key, v in event["level_y"].items():
                    if 0 <= v < h:
                        cv2.line(out, (x, round(v)), (w, round(v)), color, 1, aa)
                        tag(
                            f"Hyp. {key} {event['hypothetical'][key]:.2f}",
                            x,
                            round(v),
                            color,
                        )
                tag(
                    f"Hyp. reward/risk {event['hypothetical']['reward_to_risk']:.2f}",
                    x,
                    h - 10,
                    color,
                )
        title = d["subtype"] or d["pattern"].replace("_", " ").title()
        if confidence:
            title += f"  {d['confidence']:.1%}"
        tag(title, a, b - 3, color)
    if summary:
        tag(
            f"{len(detections)} detections  |  {sum(d['geometry_valid'] is True for d in detections)} geometry checks passed",
            8,
            h - 10,
            (56, 40, 24),
        )
    return out
