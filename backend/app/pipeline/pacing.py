"""Deterministic pacing and framing checks, measured per shot (no model call).

Strategists' notes on microdramas are mostly about rhythm: a shot that holds too long, a scene that drags,
a wide shot where nobody can be recognised. These are measurable from the shot list alone:
  - shot length relative to the episode's own cutting rhythm,
  - motion inside the shot (mean frame difference),
  - how large the biggest face is (shot scale: close-up vs wide).
"""
import cv2, numpy as np

from . import faces

STILL, MOVING = 4.0, 12.0  # median frame difference: below STILL = static shot, above MOVING = action
LONG_STILL = 3.5          # a static shot longer than this drags in short-form vertical drama
LONG_ABS = 4.5            # any (non-action) shot longer than this drags
LONG_REL = 2.5            # ... relative limit: this many times the episode's median shot length
WIN, MAX_CUTS, SLOW_MOTION = 8.0, 3, 6.0  # an 8 s window with <= 3 cuts and little motion is a slow stretch
MIN_STRETCH, MAX_STRETCH = 10.0, 14.0     # report stretches of at least 10 s, in pieces of at most 14 s


def shot_features(fr, shots):
    """Per-shot measurements: length, motion, face scale."""
    feats = []
    for a, b in shots:
        times = np.arange(a + 0.05, b, 1.0 / fr.fps)
        prev, diffs, sizes = None, [], []
        for t in times:
            f = fr.get(t)
            if f is None:
                continue
            g = cv2.cvtColor(cv2.resize(f, (90, 160)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev is not None:
                diffs.append(float(np.mean(np.abs(g - prev))))
            prev = g
        for t in np.linspace(a + 0.1, max(a + 0.1, b - 0.15), 3 if b - a > 1.5 else 1):
            f = fr.get(t)
            sizes.append(faces.largest_face(f) if f is not None else 0.0)
        feats.append(dict(start=round(a, 2), end=round(b, 2), length=round(b - a, 2),
                          motion=round(float(np.median(diffs)), 2) if diffs else 0.0,
                          face=round(max(sizes), 4)))
    return feats


def _long_shots(feats, median):
    out = []
    for f in feats:
        L, m = f["length"], f["motion"]
        if m >= MOVING:
            continue
        still = m < STILL
        limit = max(LONG_STILL, 2.0 * median) if still else max(LONG_ABS, LONG_REL * median)
        if L < limit:
            continue
        what = "almost nothing moves" if still else "the framing never changes"
        out.append(dict(
            t=f["start"], end=f["end"], category="Story", source="pacing",
            severity="critical" if L >= 2.5 * limit else "minor",
            confidence=round(min(0.95, 0.62 + 0.05 * (L - limit) + (0.05 if still else 0.0)), 2),
            description=f"This shot holds for {L:.1f} s while {what}; trim it or cut to a reaction or insert."))
    return out


def slow_stretches(feats):
    """(start, end) spans where cuts are sparse and little moves on screen."""
    dur = feats[-1]["end"]
    slow = []
    for a in np.arange(0.0, max(dur - WIN, 0) + 0.01, 1.0):
        b = a + WIN
        cuts = sum(1 for f in feats if a < f["start"] < b)
        mot = sum(f["motion"] * (min(b, f["end"]) - max(a, f["start"]))
                  for f in feats if f["end"] > a and f["start"] < b) / WIN
        slow.append(cuts <= MAX_CUTS and mot < SLOW_MOTION)
    spans, cur = [], None
    for k, s in enumerate(slow):
        if s:
            cur = [k, k + WIN] if cur is None else [cur[0], k + WIN]
        elif cur:
            spans.append(cur)
            cur = None
    if cur:
        spans.append(cur)
    out = []
    for a, b in spans:
        if b - a < MIN_STRETCH:
            continue
        n = int(np.ceil((b - a) / MAX_STRETCH))
        step = (b - a) / n
        out += [(round(a + i * step, 2), round(min(dur, a + (i + 1) * step), 2)) for i in range(n)]
    return out


def pacing_issues(feats):
    """Story/pacing issues, each with a span (t .. end).

    Two measured signals, with limits that adapt to the episode's own cutting rhythm:
      - one shot that holds too long (static shots get boring sooner; action shots are never flagged);
      - a stretch of 10 s or more with few cuts and little motion (the scene drags as a whole).
    A long shot inside a slow stretch is reported once, as the stretch."""
    if not feats:
        return []
    median = float(np.median([f["length"] for f in feats]))
    stretches = slow_stretches(feats)
    issues = [dict(t=a, end=b, category="Story", source="pacing", severity="minor",
                   confidence=round(min(0.9, 0.6 + 0.02 * (b - a)), 2),
                   description=f"The {b - a:.0f} s from here move slowly: few cuts and little action; "
                               f"tighten it or add a beat that moves the story.") for a, b in stretches]
    for i in _long_shots(feats, median):
        if not any(a - 1.0 <= i["t"] and i["end"] <= b + 1.0 for a, b in stretches):
            issues.append(i)
    return sorted(issues, key=lambda i: i["t"])


def rhythm_summary(feats):
    """Compact text for the story model: one line per shot."""
    return "\n".join(f"{i + 1:>2}. {f['start']:6.1f}-{f['end']:6.1f}s len {f['length']:4.1f}s "
                     f"motion {f['motion']:4.1f} face {f['face']:.3f}" for i, f in enumerate(feats))
