"""Cheap CV evidence for character consistency: face + hair + outfit colour signatures.
Not a verdict, only a measurable hint that is passed to the vision model."""
import cv2, numpy as np

_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def _hs(region):
    if region is None or region.size == 0:
        return None
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [12, 6], [0, 180, 0, 256])
    cv2.normalize(h, h)
    return h


def signature(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = _cascade.detectMultiScale(g, 1.1, 5, minSize=(max(40, g.shape[1] // 12),) * 2)
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    H, W = frame.shape[:2]
    face = frame[y + h // 4:y + 3 * h // 4, x + w // 4:x + 3 * w // 4]
    hair = frame[max(0, y - h // 2):y + h // 6, x:x + w]
    torso = frame[min(H - 1, y + h + h // 4):min(H, y + h * 3), max(0, x - w // 2):min(W, x + w + w // 2)]
    return dict(face=_hs(face), hair=_hs(hair), outfit=_hs(torso), size=float(w * h) / (W * H))


def compare(a, b):
    """Return similarity per part in [-1, 1] (None if a part is missing)."""
    out = {}
    for k in ("face", "hair", "outfit"):
        out[k] = None if a[k] is None or b[k] is None else round(float(cv2.compareHist(a[k], b[k], cv2.HISTCMP_CORREL)), 2)
    return out
